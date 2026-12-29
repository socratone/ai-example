"""Local terminal interaction for independent questions."""

import sys
from collections.abc import Callable


def run_chat(ask: Callable[[str], str]) -> None:
    """Read questions and display responses until the user exits."""
    # 사용자에게 종료 방법 안내
    print("질문을 입력하세요. 종료하려면 /exit를 입력하세요.")
    # 종료 명령을 받을 때까지 질문 반복 처리
    while True:
        # 사용자 입력 읽기 시도
        try:
            # prompt ← 사용자 입력에서 앞뒤 공백 제거
            prompt = input("질문> ").strip()
        # if 입력 종료 또는 Ctrl+C: 세션 종료
        except (EOFError, KeyboardInterrupt):
            print()
            return

        # if 종료 명령이면: 세션 종료
        if prompt == "/exit":
            return
        # if 빈 질문이면: 다음 입력으로 이동
        if not prompt:
            continue

        # answer ← 질문 처리 함수(프롬프트) 호출
        try:
            answer = ask(prompt)
        # if 요청 실패: 오류를 표준 오류에 출력하고 다음 질문 계속
        except Exception as exc:
            print(f"요청 실패: {exc}", file=sys.stderr)
            continue

        # 답변 출력
        print(f"AI> {answer}")
