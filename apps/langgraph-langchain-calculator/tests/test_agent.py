"""실제 OpenAI API 대신 가짜 모델을 사용한 에이전트 테스트."""

import unittest

from langchain_core.language_models.fake_chat_models import FakeMessagesListChatModel
from langchain_core.messages import AIMessage, ToolMessage

from langgraph_langchain_calculator.agent import ask, build_graph, calculate
from langgraph_langchain_calculator.calculator import evaluate


class FakeModel(FakeMessagesListChatModel):
    def bind_tools(self, tools, **kwargs):
        # 반환 ← 도구 등록을 모의하고 준비된 메시지로 응답하는 가짜 모델
        return self


def tool_call(call_id, expression):
    # 반환 ← LangChain 표준 도구 호출(이름, 수식 인자, ID)
    return {"name": "calculate", "args": {"expression": expression}, "id": call_id}


class CalculatorTests(unittest.TestCase):
    def test_arithmetic(self):
        # 검증 ← 괄호, 소수, 단항 부호 및 연산 우선순위
        self.assertEqual(evaluate("12.5 * (8 - 3)"), "62.5")
        self.assertEqual(evaluate("0.1 + 0.2"), "0.3")
        self.assertEqual(evaluate("-8 / 4 + +3"), "1")
        self.assertEqual(evaluate("2 + 3 * 4"), "14")

    def test_invalid_input(self):
        # for 허용하지 않는 수식: ValueError 발생 검증
        for expression in ("2 ** 3", "abs(-1)", "__import__('os')", "True", "1 // 2", "1 +"):
            with self.subTest(expression=expression), self.assertRaises(ValueError):
                evaluate(expression)
        # 검증 ← 도구가 0으로 나누기 오류를 문자열로 반환
        self.assertIn("계산 오류", calculate.invoke({"expression": "1 / 0"}))


class AgentTests(unittest.TestCase):
    def test_tool_loop_and_multiple_calls(self):
        # 가짜 모델 응답 ← 두 도구 호출 → 추가 도구 호출 → 최종 답변
        model = FakeModel(responses=[
            AIMessage(content="", tool_calls=[
                tool_call("call-1", "12.5 * (8 - 3)"),
                tool_call("call-2", "1 / 0"),
            ]),
            AIMessage(content="", tool_calls=[tool_call("call-3", "2 + 3")]),
            AIMessage(content="62.5와 5입니다."),
        ])
        # graph ← 가짜 모델로 그래프 구성
        graph = build_graph(model)
        # result ← 질문을 전달하고 그래프 실행
        result = graph.invoke({"messages": [{"role": "user", "content": "계산해 줘"}]})
        # results ← 실행된 ToolMessage에서 도구 호출 ID와 결과 추출
        results = {
            msg.tool_call_id: msg.content
            for msg in result["messages"]
            if isinstance(msg, ToolMessage)
        }
        # 검증 ← 정상 계산 결과, 오류 결과, 추가 계산 및 최종 답변 일치
        self.assertEqual(results["call-1"], "62.5")
        self.assertIn("계산 오류", results["call-2"])
        self.assertEqual(results["call-3"], "5")
        self.assertEqual(result["messages"][-1].content, "62.5와 5입니다.")

    def test_plain_answer_and_independent_questions(self):
        # graph ← 도구 요청 없는 가짜 모델의 두 답변으로 구성
        graph = build_graph(FakeModel(responses=[
            AIMessage(content="안녕하세요!"),
            AIMessage(content="반갑습니다."),
        ]))
        # 검증 ← 일반 질문에 도구 없이 답변
        self.assertEqual(ask(graph, "안녕"), "안녕하세요!")
        # result ← 새 메시지로 다음 질문을 독립 실행
        result = graph.invoke({"messages": [{"role": "user", "content": "반가워"}]})
        # 검증 ← 이전 대화 없이 질문과 답변만 남고 새 답변 일치
        self.assertEqual(len(result["messages"]), 2)
        self.assertEqual(result["messages"][-1].content, "반갑습니다.")


if __name__ == "__main__":
    unittest.main()
