"""API 호출 없이 터미널 동작을 검증한다."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from langgraph_langchain_calculator.cli import run_chat


class CliTests(unittest.TestCase):
    def test_questions_and_exit(self) -> None:
        # prompts ← 실제로 처리된 질문을 기록할 목록
        prompts = []
        # output ← 표준 출력 캡처 버퍼
        output = io.StringIO()
        # 가짜 입력 ← 빈 질문, 공백 포함 수식, 종료 명령 순서로 전달
        with patch("builtins.input", side_effect=[" ", " 12.5 * (8 - 3) ", "/exit"]):
            with redirect_stdout(output):
                # 채팅 실행 ← 질문을 기록하고 고정 답변 62.5 반환
                run_chat(lambda prompt: prompts.append(prompt) or "62.5")
        # 검증 ← 빈 질문 및 종료 명령 제외, 수식의 앞뒤 공백 제거
        self.assertEqual(prompts, ["12.5 * (8 - 3)"])
        # 검증 ← 표준 출력에 답변 표시
        self.assertIn("AI> 62.5", output.getvalue())

    def test_error_then_recovery(self) -> None:
        # calls ← 질문 처리 횟수 카운터 초기화
        calls = 0

        def ask(prompt: str) -> str:
            nonlocal calls
            # calls ← 기존 횟수 + 1
            calls += 1
            # if 첫 호출이면: 오류 발생, 이후 호출은 정상 답변
            if calls == 1:
                raise RuntimeError("일시적인 오류")
            return "복구됨"

        # 버퍼 준비 ← 표준 출력과 오류 출력 각각 캡처
        output = io.StringIO()
        errors = io.StringIO()
        # 가짜 입력으로 첫 질문 오류 → 다음 질문 복구 → 종료를 재현
        with patch("builtins.input", side_effect=["첫 질문", "다시", "/exit"]):
            with redirect_stdout(output), redirect_stderr(errors):
                run_chat(ask)
        # 검증 ← 오류 이후에도 두 질문 처리
        self.assertEqual(calls, 2)
        # 검증 ← 오류 메시지 출력
        self.assertIn("요청 실패: 일시적인 오류", errors.getvalue())
        # 검증 ← 이후 정상 답변 출력
        self.assertIn("AI> 복구됨", output.getvalue())


if __name__ == "__main__":
    unittest.main()
