"""실제 OpenAI API 대신 가짜 모델을 사용한 에이전트 테스트."""

import unittest

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage

from langgraph_langchain_calculator.agent import ask, build_graph, calculate
from langgraph_langchain_calculator.calculator import evaluate


class FakeModel(FakeMessagesListChatModel):
    # 실제 모델처럼 도구를 등록할 수 있게 한다. 응답은 미리 지정한 메시지로 대체한다.
    def bind_tools(self, tools, **kwargs):
        return self


def tool_call(call_id, expression):
    # LangChain에서 표준화한 도구 호출 메시지 형식이다.
    return {"name": "calculate", "args": {"expression": expression}, "id": call_id}


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        self.assertEqual(evaluate("12.5 * (8 - 3)"), "62.5")
        self.assertEqual(evaluate("0.1 + 0.2"), "0.3")
        self.assertEqual(evaluate("-8 / 4 + +3"), "1")
        self.assertEqual(evaluate("2 + 3 * 4"), "14")

    def test_invalid_input(self):
        for expression in ("2 ** 3", "abs(-1)", "__import__('os')", "True", "1 // 2", "1 +"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate(expression)
        self.assertIn("계산 오류", calculate.invoke({"expression": "1 / 0"}))


class AgentTests(unittest.TestCase):
    def test_tool_loop_and_multiple_calls(self):
        # 모델이 두 번의 도구 호출을 요청하고, 이후 다시 한 번 계산하도록 한다.
        model = FakeModel(responses=[
            AIMessage(content="", tool_calls=[
                tool_call("call-1", "12.5 * (8 - 3)"),
                tool_call("call-2", "1 / 0"),
            ]),
            AIMessage(content="", tool_calls=[tool_call("call-3", "2 + 3")]),
            AIMessage(content="62.5와 5입니다."),
        ])
        graph = build_graph(model)
        result = graph.invoke({"messages": [{"role": "user", "content": "계산해 줘"}]})
        # 최종 답변뿐 아니라 실제 도구 결과가 연결되었는지도 확인한다.
        results = {
            msg.tool_call_id: msg.content
            for msg in result["messages"]
            if isinstance(msg, ToolMessage)
        }
        self.assertEqual(results["call-1"], "62.5")
        self.assertIn("계산 오류", results["call-2"])
        self.assertEqual(results["call-3"], "5")
        self.assertEqual(result["messages"][-1].content, "62.5와 5입니다.")

    def test_plain_answer_and_independent_questions(self):
        graph = build_graph(FakeModel(responses=[
            AIMessage(content="안녕하세요!"),
            AIMessage(content="반갑습니다."),
        ]))
        self.assertEqual(ask(graph, "안녕"), "안녕하세요!")
        result = graph.invoke({"messages": [{"role": "user", "content": "반가워"}]})
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(result["messages"][-1].content, "반갑습니다.")


if __name__ == "__main__":
    unittest.main()
