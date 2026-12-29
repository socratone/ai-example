import argparse
import math
from pathlib import Path
import sys

import pymupdf

from .splitter import SplitError, split_pdf


def main() -> int:
    # 실행 옵션 정의 ← 입력 PDF, 출력 경로, 단수, DPI, 여백, 페이지 범위, OCR 언어
    parser = argparse.ArgumentParser(description="Split an exam PDF into one PNG per question.")
    parser.add_argument("pdf", type=Path, help="input exam PDF")
    parser.add_argument("-o", "--output", type=Path, help="new output directory (default: <pdf stem>-questions)")
    parser.add_argument("--columns", choices=["auto", "1", "2"], default="auto")
    parser.add_argument("--dpi", type=int, default=200)
    parser.add_argument("--header", type=float, default=24, help="ignored header height in PDF points")
    parser.add_argument("--footer", type=float, default=24, help="ignored footer height in PDF points")
    parser.add_argument("--start-page", type=int, default=1, help="first PDF page to read, starting at 1")
    parser.add_argument("--end-page", type=int, help="last PDF page to read, inclusive")
    parser.add_argument("--ocr", metavar="LANG", help="run Tesseract OCR (e.g. eng or kor+eng)")
    # args ← 터미널 입력 파싱
    args = parser.parse_args()
    # if DPI가 72~400 범위를 벗어나면: 옵션 오류
    if not 72 <= args.dpi <= 400:
        parser.error("--dpi must be between 72 and 400")
    # if 머리말·꼬리말 높이가 유한하지 않거나 음수이면: 옵션 오류
    if any(not math.isfinite(value) or value < 0 for value in (args.header, args.footer)):
        parser.error("--header and --footer must be finite, nonnegative values")

    # output ← 지정 경로 또는 PDF 파일명에 -questions를 붙인 경로
    output = args.output or args.pdf.with_name(f"{args.pdf.stem}-questions")
    # files ← 옵션을 전달하여 PDF의 문항별 PNG 생성
    try:
        files = split_pdf(
            args.pdf,
            output,
            columns=args.columns,
            dpi=args.dpi,
            header=args.header,
            footer=args.footer,
            start_page=args.start_page,
            end_page=args.end_page,
            ocr_language=args.ocr,
        )
    # if 분할·파일 오류: 표준 오류에 내용 출력, 실패 코드 1 반환
    except (SplitError, OSError, pymupdf.FileDataError, pymupdf.EmptyFileError, pymupdf.FileNotFoundError) as exc:
        print(f"Error: {exc}", file=sys.stderr)
        return 1

    # for 생성된 파일: 경로 출력
    for path in files:
        print(path)
    # 성공 종료 코드 0 반환
    return 0


# 직접 실행할 때 main 결과를 종료 코드로 사용
if __name__ == "__main__":
    raise SystemExit(main())
