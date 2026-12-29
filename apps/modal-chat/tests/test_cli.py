"""Tests for local chat interaction without a Modal account or GPU."""

import io
import unittest
from contextlib import redirect_stderr, redirect_stdout
from unittest.mock import patch

from modal_chat.cli import run_chat


class ChatCliTests(unittest.TestCase):
    def test_independent_questions_and_exit(self) -> None:
        # prompts ← 실제 전달된 질문을 기록할 목록
        prompts = []

        def ask(prompt: str) -> str:
            # 질문 기록 후 해당 질문을 포함한 가짜 답변 반환
            prompts.append(prompt)
            return f"답변: {prompt}"

        # 표준 출력 캡처 버퍼 준비
        output = io.StringIO()
        # 가짜 입력 ← 빈 질문, 공백 포함 질문, 둘째 질문, 종료 명령
        with patch("builtins.input", side_effect=["  ", "  첫 질문  ", "둘째 질문", "/exit"]):
            with redirect_stdout(output):
                # 채팅 실행 ← 실제 Modal 대신 가짜 질문 처리 함수 호출
                run_chat(ask)

        # 검증 ← 두 질문이 공백 제거되어 독립적으로 전달
        self.assertEqual(prompts, ["첫 질문", "둘째 질문"])
        # 검증 ← 첫째와 둘째 답변 모두 출력
        self.assertIn("AI> 답변: 첫 질문", output.getvalue())
        self.assertIn("AI> 답변: 둘째 질문", output.getvalue())

    def test_remote_error_does_not_end_session(self) -> None:
        # calls ← 질문 처리 횟수 초기화
        calls = 0

        def ask(prompt: str) -> str:
            nonlocal calls
            # calls ← 기존 횟수 + 1
            calls += 1
            # if 첫 요청이면: 원격 오류 발생, 이후 요청은 정상 답변
            if calls == 1:
                raise RuntimeError("일시적인 오류")
            return "복구됨"

        # 버퍼 준비 ← 표준 출력과 오류 출력 각각 캡처
        output = io.StringIO()
        errors = io.StringIO()
        # 가짜 입력으로 오류 발생 → 다음 질문 복구 → 종료 절차 실행
        with patch("builtins.input", side_effect=["첫 질문", "다시", "/exit"]):
            with redirect_stdout(output), redirect_stderr(errors):
                run_chat(ask)

        # 검증 ← 오류 이후에도 두 질문 처리 및 오류·복구 메시지 출력
        self.assertEqual(calls, 2)
        self.assertIn("요청 실패: 일시적인 오류", errors.getvalue())
        self.assertIn("AI> 복구됨", output.getvalue())

    def test_end_of_input_exits(self) -> None:
        # 검증 ← 입력 스트림 종료 시 원격 요청 없이 채팅 종료
        with patch("builtins.input", side_effect=EOFError):
            with redirect_stdout(io.StringIO()):
                run_chat(lambda _: self.fail("should not send a question"))


if __name__ == "__main__":
    unittest.main()
