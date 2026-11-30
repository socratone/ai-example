"""API 키 없이 계산기와 그래프를 검증한다."""

import unittest
from unittest.mock import Mock

from openai.types.chat import ChatCompletionMessage

from langgraph_calculator.agent import ask, build_graph, calculate
from langgraph_calculator.calculator import evaluate


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(evaluate("12.5 * (8 - 3)"), "62.5")
        self.assertEqual(evaluate("0.1 + 0.2"), "0.3")
        self.assertEqual(evaluate("-8 / 4 + +3"), "1")
        self.assertEqual(evaluate("2 + 3 * 4"), "14")

    def test_rejects_unsupported_expressions(self):
        for expression in ("2 ** 3", "abs(-1)", "__import__('os')", "True", "1 // 2"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate(expression)

    def test_invalid_and_zero_division(self):
        with self.assertRaisesRegex(ValueError, "0으로 나눌"):
            evaluate("1 / 0")
        with self.assertRaises(ValueError):
            evaluate("1 +")
        self.assertIn("계산 오류", calculate("1 / 0"))


def tool_call(call_id, arguments):
    # 실제 SDK 응답과 동일한 형태의 가짜 도구 호출을 만든다.
    return {
        "id": call_id,
        "type": "function",
        "function": {"name": "calculate", "arguments": arguments},
    }


def fake_client(*messages):
    # 네트워크 대신 지정한 모델 응답을 순서대로 반환한다.
    client = Mock()
    client.chat.completions.create.side_effect = [
        Mock(choices=[Mock(message=ChatCompletionMessage(**message))])
        for message in messages
    ]
    return client


class AgentTests(unittest.TestCase):
    def test_tool_route_and_plain_answer(self):
        client = fake_client(
            {"role": "assistant", "tool_calls": [
                tool_call("call-1", '{"expression":"12.5 * (8 - 3)"}'),
                tool_call("call-2", '{"expression":"2+3"}'),
            ]},
            {"role": "assistant", "content": "결과는 62.5와 5입니다."},
            {"role": "assistant", "content": "안녕하세요!"},
        )
        graph = build_graph(client)
        self.assertEqual(ask(graph, "계산해 줘"), "결과는 62.5와 5입니다.")
        self.assertEqual(ask(graph, "안녕"), "안녕하세요!")
        calls = client.chat.completions.create.call_args_list

        # 두 번째 API 호출에 두 계산 결과가 원래 호출 ID와 함께 들어갔는지 확인한다.
        self.assertEqual(calls[1].kwargs["messages"][-2:], [
            {"role": "tool", "tool_call_id": "call-1", "content": "62.5"},
            {"role": "tool", "tool_call_id": "call-2", "content": "5"},
        ])
        self.assertEqual(len(calls[0].kwargs["tools"]), 1)
        self.assertEqual(len(calls[2].kwargs["messages"]), 2)

    def test_repeated_tool_calls_and_error(self):
        client = fake_client(
            {"role": "assistant", "tool_calls": [
                tool_call("call-1", '{"expression":"1/0"}'),
            ]},
            {"role": "assistant", "tool_calls": [
                tool_call("call-2", '{"expression":"2+2"}'),
            ]},
            {"role": "assistant", "content": "4"},
        )
        self.assertEqual(ask(build_graph(client), "계산"), "4")
        calls = client.chat.completions.create.call_args_list
        self.assertIn("계산 오류", calls[1].kwargs["messages"][-1]["content"])
        self.assertEqual(calls[2].kwargs["messages"][-1]["content"], "4")

    def test_invalid_json(self):
        client = fake_client(
            {"role": "assistant", "tool_calls": [tool_call("call-1", "invalid")]},
            {"role": "assistant", "content": "인자 오류"},
        )
        self.assertEqual(ask(build_graph(client), "계산"), "인자 오류")
        self.assertIn("계산 오류", client.chat.completions.create.call_args.kwargs["messages"][-1]["content"])


if __name__ == "__main__":
    unittest.main()
