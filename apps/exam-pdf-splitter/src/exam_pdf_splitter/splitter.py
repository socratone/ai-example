from dataclasses import dataclass, field
from pathlib import Path
import re
from tempfile import TemporaryDirectory
from unicodedata import normalize

from PIL import Image, ImageOps
import pymupdf

# QUESTION ← 문항 번호(선택적 문항/문제/Q 접두어, 숫자 1~3자리, 마침표/괄호) 패턴
QUESTION = re.compile(r"^(?:문항\s*|문제\s*|Q\s*)?(\d{1,3})\s*[.)](?!\d)", re.IGNORECASE)
# PASSAGE ← 여러 문항이 공유하는 [시작~끝] 지문 번호 패턴
PASSAGE = re.compile(r"^\[\s*(\d{1,3})\s*[~∼–—-]\s*(\d{1,3})\s*\]")
# 번호 위 여백 2pt, 문항 시작 위치 허용 들여쓰기 14pt 설정
MARKER_PADDING = 2
MARKER_INDENT = 14


class SplitError(Exception):
    """The PDF cannot be split with the current settings."""


# Marker ← 문항 번호 또는 지문 번호 범위와 페이지 좌표
@dataclass(frozen=True)
class Marker:
    first: int
    last: int | None
    x: float
    y: float


# Crop ← PDF 페이지 번호와 잘라낼 사각형
@dataclass(frozen=True)
class Crop:
    page: int
    rect: pymupdf.Rect


# Block ← 시작 마커와 같은 문항/지문에 속하는 잘라낼 영역 목록
@dataclass
class Block:
    marker: Marker
    crops: list[Crop] = field(default_factory=list)


def page_markers(
    page: pymupdf.Page,
    top: float,
    bottom: float,
    ocr_language: str | None,
) -> list[Marker]:
    # text_page ← 기본 텍스트 추출 사용 (OCR 미지정)
    text_page = None
    # if OCR 언어가 지정되면: 전체 페이지에서 250 DPI OCR 수행
    if ocr_language:
        try:
            text_page = page.get_textpage_ocr(language=ocr_language, dpi=250, full=True)
        # if OCR 오류: 페이지 번호와 Tesseract 언어 데이터 안내를 포함한 분할 오류
        except (RuntimeError, ValueError) as exc:
            raise SplitError(
                f"Page {page.number + 1}: OCR failed. Check Tesseract and its "
                f"'{ocr_language}' language data. {exc}"
            ) from exc

    # markers ← 빈 마커 목록
    markers = []
    # page_data ← 이미지 보존 옵션을 끄고 페이지의 텍스트 블록 추출
    page_data = page.get_text(
        "dict",
        flags=pymupdf.TEXTFLAGS_DICT & ~pymupdf.TEXT_PRESERVE_IMAGES,
        textpage=text_page,
    )
    # for 각 텍스트 블록과 라인: 번호 후보 확인
    for block in page_data["blocks"]:
        for line in block.get("lines", []):
            # rect ← 텍스트 영역을 페이지 회전 행렬로 변환
            rect = pymupdf.Rect(line["bbox"]) * page.rotation_matrix
            # if 머리말/꼬리말 영역이면: 건너뛰기
            if not top <= rect.y0 < bottom:
                continue
            # line_text ← 텍스트 조각 연결 → NFKC 정규화 → 앞 공백 제거
            line_text = normalize("NFKC", "".join(span["text"] for span in line["spans"])).lstrip()
            # if 공유 지문 패턴이면: 시작/끝 번호가 유효할 때 위치와 함께 저장
            if match := PASSAGE.match(line_text):
                first, last = map(int, match.groups())
                if 0 < first <= last:
                    markers.append(Marker(first, last, rect.x0, rect.y0))
            # else if 양수 문항 번호 패턴이면: 단일 문항 마커 저장
            elif (match := QUESTION.match(line_text)) and int(match[1]) > 0:
                markers.append(Marker(int(match[1]), None, rect.x0, rect.y0))
    # 반환 ← 페이지에서 발견한 문항·지문 마커
    return markers


def looks_two_column(markers: list[Marker], width: float) -> bool:
    # questions ← 공유 지문을 제외한 문항 마커
    questions = [marker for marker in markers if marker.last is None]
    # 반환 ← 왼쪽 28% 미만과 오른쪽 50~73% 구간에 문항 시작이 모두 있으면 2단으로 판단
    return (
        any(marker.x < width * 0.28 for marker in questions)
        and any(width * 0.50 <= marker.x < width * 0.73 for marker in questions)
    )


def lane_markers(markers: list[Marker], left: float, right: float) -> list[Marker]:
    # candidates ← 현재 단의 가로 범위에 속하는 마커
    candidates = [marker for marker in markers if left <= marker.x < right]
    # starts ← 일반 문항 마커의 x 좌표
    starts = [marker.x for marker in candidates if marker.last is None]
    # if 일반 문항이 있으면: 가장 왼쪽 기준에서 14pt 이내 문항만 유지 (공유 지문은 예외)
    if starts:
        margin = min(starts)
        candidates = [
            marker
            for marker in candidates
            if marker.last is not None or marker.x <= margin + MARKER_INDENT
        ]
    # 반환 ← y 좌표 오름차순 마커 (위에서 아래로 읽기)
    return sorted(candidates, key=lambda marker: marker.y)


def collect_blocks(
    pages: list[tuple[pymupdf.Page, list[Marker]]],
    columns: str,
    header: float,
    footer: float,
) -> list[Block]:
    # two_columns ← 2단 강제 또는 자동 모드에서 어느 페이지든 2단 감지
    # 감지된 단수는 다음 페이지로 이어지는 문항에도 공통 적용
    two_columns = columns == "2" or (
        columns == "auto" and any(looks_two_column(markers, page.rect.width) for page, markers in pages)
    )
    # blocks ← 발견된 문항/지문 블록 목록, current ← 현재 이어지는 블록
    blocks = []
    current = None
    # for 각 페이지: 머리말·꼬리말을 제외한 영역과 중앙 경계 계산
    for page, markers in pages:
        box = page.rect
        top = box.y0 + header
        bottom = box.y1 - footer
        middle = box.x0 + box.width / 2
        # lanes ← 2단이면 좌·우 구간, 아니면 페이지 전체 구간
        lanes = [(box.x0, middle), (middle, box.x1)] if two_columns else [(box.x0, box.x1)]
        # for 읽기 순서대로 각 단: 중앙 경계 주변 3pt 제외 및 커서 초기화
        for left, right in lanes:
            crop_left = left + 3 if left == middle else left
            crop_right = right - 3 if right == middle else right
            cursor = top
            # for 단의 번호 마커를 위에서 아래로 순회
            for marker in lane_markers(markers, left, right):
                # boundary ← 문항 시작점에서 위쪽 2pt 여백 확보 (본문 상단보다 위로 가지 않음)
                boundary = max(top, marker.y - MARKER_PADDING)
                # if 이전 블록이 있고 커서부터 새 경계까지 영역이 있으면: 이전 블록에 해당 영역 추가
                if current is not None and cursor < boundary:
                    current.crops.append(Crop(page.number, pymupdf.Rect(crop_left, cursor, crop_right, boundary)))
                # current ← 새 번호의 블록, blocks에 등록하고 커서를 새 시작 경계로 이동
                current = Block(marker)
                blocks.append(current)
                cursor = boundary
            # if 단의 끝까지 남은 영역이 있으면: 현재 블록에 추가 (다음 단·페이지로 연결 가능)
            if current is not None and cursor < bottom:
                current.crops.append(Crop(page.number, pymupdf.Rect(crop_left, cursor, crop_right, bottom)))
    # 반환 ← 읽기 순서대로 모은 문항과 지문 블록
    return blocks


def render_crop(document: pymupdf.Document, crop: Crop, dpi: int) -> Image.Image | None:
    # pixmap ← 지정 페이지 및 사각형을 지정 DPI로 렌더링
    pixmap = document[crop.page].get_pixmap(dpi=dpi, clip=crop.rect)
    # pixels ← RGB 이미지로 변환
    pixels = Image.frombytes("RGB", (pixmap.width, pixmap.height), pixmap.samples)
    # bounds ← 회색조 반전 후 밝기 임계값 35를 넘는 픽셀의 경계 상자 (거의 흰 배경 제외)
    bounds = ImageOps.invert(pixels.convert("L")).point(lambda value: 255 if value > 35 else 0).getbbox()
    # if 내용 경계가 없으면: 빈 이미지로 판단해 None 반환
    if bounds is None:
        return None
    # top, bottom ← 내용의 위아래 8픽셀 여백을 이미지 범위 안에서 계산
    top = max(0, bounds[1] - 8)
    bottom = min(pixels.height, bounds[3] + 8)
    # 반환 ← 가로폭은 유지하고 위·아래 빈 여백만 제거한 이미지
    return pixels.crop((0, top, pixels.width, bottom))


def save_question(
    document: pymupdf.Document,
    crops: list[Crop],
    path: Path,
    dpi: int,
) -> None:
    # images ← 유효하게 렌더링한 조각 이미지 목록
    images = []
    # for 문항의 PDF 조각: 이미지로 렌더링하고 빈 영역이 아니면 목록에 추가
    for crop in crops:
        image = render_crop(document, crop, dpi)
        if image is not None:
            images.append(image)
    # if 저장할 이미지가 없으면: 빈 문항 오류
    if not images:
        raise SplitError(f"{path.stem}: the detected area is blank.")

    # gap ← DPI 기준 조각 간 간격
    gap = round(dpi / 12)
    # width ← 가장 넓은 조각, height ← 전체 높이와 조각 사이 간격의 합
    width = max(image.width for image in images)
    height = sum(image.height for image in images) + gap * (len(images) - 1)
    # combined ← 문항 조각을 담을 흰색 RGB 캔버스
    combined = Image.new("RGB", (width, height), "white")
    y = 0
    # for 각 조각: 현재 y 위치에 붙이고 높이와 간격만큼 이동
    for image in images:
        combined.paste(image, (0, y))
        y += image.height + gap
    # 완성된 문항 이미지를 DPI 정보와 함께 PNG 파일로 저장
    combined.save(path, dpi=(dpi, dpi))


def split_pdf(
    source: Path,
    output: Path,
    *,
    columns: str = "auto",
    dpi: int = 200,
    header: float = 24,
    footer: float = 24,
    start_page: int = 1,
    end_page: int | None = None,
    ocr_language: str | None = None,
) -> list[Path]:
    # if 출력 경로가 이미 존재하거나 심볼릭 링크이면: 덮어쓰기 방지 오류
    if output.exists() or output.is_symlink():
        raise SplitError(f"Output already exists: {output}")

    # PDF 열기 (작업 종료 시 닫기)
    with pymupdf.open(source, filetype="pdf") as document:
        # if 암호 보호 PDF이면: 오류
        if document.needs_pass:
            raise SplitError("The PDF is password-protected.")
        # last_page ← 지정한 마지막 페이지 또는 PDF 전체 페이지 수
        last_page = document.page_count if end_page is None else end_page
        # if 요청 페이지 범위가 실제 PDF 범위를 벗어나면: 오류
        if not 1 <= start_page <= last_page <= document.page_count:
            raise SplitError(f"Use an inclusive page range within 1–{document.page_count}.")

        # pages ← 페이지와 마커 목록
        pages = []
        # for 선택된 페이지: 본문 경계 계산 (페이지 입력값은 1부터 시작)
        for page in document.pages(start_page - 1, last_page):
            top = page.rect.y0 + header
            bottom = page.rect.y1 - footer
            # if 머리말·꼬리말 제외 후 본문이 남지 않으면: 오류
            if top >= bottom:
                raise SplitError(f"Page {page.number + 1}: header and footer leave no content area.")
            # markers ← 번호 및 지문 마커 추출 후 페이지와 함께 목록에 추가
            markers = page_markers(page, top, bottom, ocr_language)
            pages.append((page, markers))
        # blocks ← 페이지 순서와 단수에 맞춰 문항·지문 영역 수집
        blocks = collect_blocks(pages, columns, header, footer)
        # questions ← 단일 문항 블록 선택
        questions = [block for block in blocks if block.marker.last is None]
        # if 문항이 없으면: OCR 사용 등을 안내하는 오류
        if not questions:
            raise SplitError("No numbered questions found. For scanned PDFs, try --ocr eng or --ocr kor+eng.")
        # numbers ← 문항 번호 목록
        numbers = [block.marker.first for block in questions]
        # if 중복 번호가 있으면: 단수, 여백, 페이지 범위 점검 안내 오류
        if len(set(numbers)) != len(numbers):
            raise SplitError(
                "Duplicate question numbers detected. Check --columns and header/footer margins, "
                "or select one section with --start-page and --end-page."
            )

        # passages ← 여러 문항에서 공유하는 지문 블록 선택
        passages = [block for block in blocks if block.marker.last is not None]
        # 출력 상위 폴더가 없으면 생성
        output.parent.mkdir(parents=True, exist_ok=True)
        # 임시 작업 폴더 생성 (분할 실패 시 불완전한 결과를 최종 폴더에 남기지 않음)
        with TemporaryDirectory(dir=output.parent) as temp:
            # staged ← 임시 출력 디렉터리 생성, filenames ← 빈 파일 이름 목록
            staged = Path(temp) / "questions"
            staged.mkdir()
            filenames = []
            # for 각 문항: 문항 번호와 공유 지문 조각 목록 준비
            for question in questions:
                number = question.marker.first
                shared_crops = []
                # for 각 공유 지문: 문항 번호가 범위에 포함되면 지문 조각을 추가
                for passage in passages:
                    start, end = passage.marker.first, passage.marker.last
                    if end is not None and start <= number <= end:
                        shared_crops.extend(passage.crops)
                # filename ← 문항 번호를 3자리로 채운 PNG 파일명
                filename = f"question-{number:03d}.png"
                # 공유 지문 조각 + 현재 문항 조각을 순서대로 합쳐 저장
                save_question(document, [*shared_crops, *question.crops], staged / filename, dpi)
                # 생성된 파일 이름 기록
                filenames.append(filename)
            # 모든 문항 저장이 성공하면 임시 결과 폴더를 최종 경로로 이동
            staged.rename(output)
    # 반환 ← 생성된 문항 PNG 파일들의 최종 경로
    return [output / filename for filename in filenames]
