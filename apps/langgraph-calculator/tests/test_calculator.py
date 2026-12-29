"""API 키 없이 계산기와 그래프를 검증한다."""

import unittest
from unittest.mock import Mock

from openai.types.chat import ChatCompletionMessage

from langgraph_calculator.agent import ask, build_graph, calculate
from langgraph_calculator.calculator import evaluate


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        # 검증 ← 괄호, 소수, 단항 부호, 연산 우선순위 계산
        self.assertEqual(evaluate("12.5 * (8 - 3)"), "62.5")
        self.assertEqual(evaluate("0.1 + 0.2"), "0.3")
        self.assertEqual(evaluate("-8 / 4 + +3"), "1")
        self.assertEqual(evaluate("2 + 3 * 4"), "14")

    def test_rejects_unsupported_expressions(self):
        # for 허용하지 않는 수식: ValueError 발생 검증
        for expression in ("2 ** 3", "abs(-1)", "__import__('os')", "True", "1 // 2"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate(expression)

    def test_invalid_and_zero_division(self):
        # 검증 ← 0으로 나누면 오류 발생
        with self.assertRaisesRegex(ValueError, "0으로 나눌"):
            evaluate("1 / 0")
        # 검증 ← 문법 오류 수식 거부
        with self.assertRaises(ValueError):
            evaluate("1 +")
        # 검증 ← 도구가 예외 대신 계산 오류 문자열 반환
        self.assertIn("계산 오류", calculate("1 / 0"))


def tool_call(call_id, arguments):
    # 반환 ← SDK 응답 형식의 가짜 calculate 도구 호출 (ID, 이름, JSON 인자)
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "calculate", "arguments": arguments},
    }


def fake_client(*messages):
    # client ← 네트워크를 사용하지 않는 가짜 OpenAI 클라이언트
    client = Mock()
    # LLM 호출 시 준비된 메시지를 SDK 응답 형식으로 순서대로 반환
    client.chat.completions.create.side_effect = [
        Mock(choices=[Mock(message=ChatCompletionMessage(**message))])
        for message in messages
    ]
    # 반환 ← 가짜 클라이언트
    return client


class AgentTests(unittest.TestCase):
    def test_tool_route_and_plain_answer(self):
        # 가짜 모델 응답 ← 두 도구 호출 → 계산 답변 → 일반 질문 답변
        client = fake_client(
            {"role": "assistant", "tool_calls": [
                tool_call("call-1", '{"expression":"12.5 * (8 - 3)"}'),
                tool_call("call-2", '{"expression":"2+3"}'),
            ]},
            {"role": "assistant", "content": "결과는 62.5와 5입니다."},
            {"role": "assistant", "content": "안녕하세요!"},
        )
        # graph ← 가짜 클라이언트로 계산 그래프 구성
        graph = build_graph(client)
        # 검증 ← 계산 질문과 일반 질문의 답변 일치
        self.assertEqual(ask(graph, "계산해 줘"), "결과는 62.5와 5입니다.")
        self.assertEqual(ask(graph, "안녕"), "안녕하세요!")
        # calls ← 가짜 모델 API 호출 기록
        calls = client.chat.completions.create.call_args_list

        # 검증 ← 두 번째 모델 호출에 도구 결과와 원래 도구 요청 ID가 연결됨
        self.assertEqual(calls[1].kwargs["messages"][-2:], [
            {"role": "tool", "tool_call_id": "call-1", "content": "62.5"},
            {"role": "tool", "tool_call_id": "call-2", "content": "5"},
        ])
        # 검증 ← 등록 도구는 1개, 다음 질문은 이전 대화 없는 초기 메시지 2개
        self.assertEqual(len(calls[0].kwargs["tools"]), 1)
        self.assertEqual(len(calls[2].kwargs["messages"]), 2)

    def test_repeated_tool_calls_and_error(self):
        # 가짜 모델 응답 ← 0으로 나누기 요청 → 다시 계산 요청 → 최종 답변
        client = fake_client(
            {"role": "assistant", "tool_calls": [
                tool_call("call-1", '{"expression":"1/0"}'),
            ]},
            {"role": "assistant", "tool_calls": [
                tool_call("call-2", '{"expression":"2+2"}'),
            ]},
            {"role": "assistant", "content": "4"},
        )
        # 검증 ← 계산 오류 뒤 재호출하여 정상 답변
        self.assertEqual(ask(build_graph(client), "계산"), "4")
        # calls ← 모델 호출 기록
        calls = client.chat.completions.create.call_args_list
        # 검증 ← 오류 결과와 이후 정상 결과가 각각 모델에 전달
        self.assertIn("계산 오류", calls[1].kwargs["messages"][-1]["content"])
        self.assertEqual(calls[2].kwargs["messages"][-1]["content"], "4")

    def test_invalid_json(self):
        # 가짜 모델 응답 ← 잘못된 JSON 도구 인자 → 인자 오류 답변
        client = fake_client(
            {"role": "assistant", "tool_calls": [tool_call("call-1", "invalid")]},
            {"role": "assistant", "content": "인자 오류"},
        )
        # 검증 ← 잘못된 인자도 도구 오류 메시지로 전달되어 답변 생성
        self.assertEqual(ask(build_graph(client), "계산"), "인자 오류")
        self.assertIn("계산 오류", client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
