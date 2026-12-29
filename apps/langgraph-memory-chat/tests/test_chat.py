"""실제 모델 API 없이 대화 상태와 SQLite 영속화를 검증한다."""

import io
import tempfile
import unittest
from contextlib import redirect_stdout
from pathlib import Path
from unittest.mock import patch

from langchain_core.messages import AIMessage, HumanMessage
from langchain_core.runnables import RunnableLambda
from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph_memory_chat.app import run_chat
from langgraph_memory_chat.chat import build_graph


class MemoryChatTest(unittest.TestCase):
    def setUp(self):
        # 임시 폴더 생성 및 테스트 종료 시 제거 등록
        temp = tempfile.TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        # db_path ← 테스트 전용 SQLite 파일 경로
        self.db_path = str(Path(temp.name) / "chat.sqlite3")
        # calls ← 가짜 모델에 전달된 메시지 목록 기록
        self.calls = []

        def fake_model(messages):
            # 모델 입력의 역할과 본문 기록
            self.calls.append([(message.type, message.content) for message in messages])
            # 반환 ← 실제 API 대신 마지막 질문을 포함하는 가짜 답변
            return AIMessage(content=f"응답: {messages[-1].content}")

        # model ← 실제 API를 사용하지 않는 LangChain Runnable
        self.model = RunnableLambda(fake_model)
        # config ← 기본 대화 식별자
        self.config = {"configurable": {"thread_id": "first"}}

    def test_memory_across_turns(self):
        # SQLite 체크포인터와 그래프 생성
        with SqliteSaver.from_conn_string(self.db_path) as saver:
            graph = build_graph(self.model, saver)
            # 첫 질문 실행 → 같은 thread_id로 두 번째 질문 실행
            graph.invoke({"messages": [HumanMessage(content="첫 질문")]}, self.config)
            result = graph.invoke({"messages": [HumanMessage(content="두 번째 질문")]}, self.config)

            # 검증 ← 모델이 이전 질문과 답변을 포함한 전체 대화를 전달받음
            self.assertEqual(self.calls[-1][1:], [
                ("human", "첫 질문"), ("ai", "응답: 첫 질문"),
                ("human", "두 번째 질문"),
            ])
            # 검증 ← 상태에 질문·답변 4개가 있고 시스템 지침은 저장되지 않음
            self.assertEqual([message.type for message in result["messages"]],
                             ["human", "ai", "human", "ai"])

    def test_reopen_and_isolate_threads(self):
        # 첫 연결에서 대화 저장 후 SQLite 연결 닫기
        with SqliteSaver.from_conn_string(self.db_path) as saver:
            graph = build_graph(self.model, saver)
            graph.invoke({"messages": [HumanMessage(content="기억할 내용")]}, self.config)

        # 새 SQLite 연결과 그래프 생성 (앱 재실행 상황)
        with SqliteSaver.from_conn_string(self.db_path) as saver:
            graph = build_graph(self.model, saver)
            # 검증 ← 같은 thread_id의 저장된 상태를 모델 호출 없이 복원
            history = graph.get_state(self.config).values["messages"]
            self.assertEqual([message.content for message in history],
                             ["기억할 내용", "응답: 기억할 내용"])
            self.assertEqual(len(self.calls), 1)
            # 같은 대화에 이어서 질문
            graph.invoke({"messages": [HumanMessage(content="계속")]}, self.config)
            # 검증 ← 이전 사용자 질문과 답변이 새 모델 입력에 포함됨
            self.assertEqual(self.calls[-1][1:], [
                ("human", "기억할 내용"), ("ai", "응답: 기억할 내용"), ("human", "계속"),
            ])

            # 다른 thread_id로 첫 질문 실행
            other = {"configurable": {"thread_id": "second"}}
            result = graph.invoke({"messages": [HumanMessage(content="별도 질문")]}, other)
            # 검증 ← 다른 대화의 기록이 섞이지 않고 첫 대화도 그대로 유지
            self.assertEqual(self.calls[-1][1:], [("human", "별도 질문")])
            self.assertEqual(len(result["messages"]), 2)
            self.assertEqual(len(graph.get_state(self.config).values["messages"]), 4)

    def test_cli_history_without_model_call(self):
        # 저장된 대화가 없는 초기 상태와 출력 캡처 준비
        with SqliteSaver.from_conn_string(self.db_path) as saver:
            graph = build_graph(self.model, saver)
            output = io.StringIO()
            # 가짜 입력 ← 기록 조회, 빈 입력, 질문, 기록 조회, 종료
            with patch("builtins.input", side_effect=["/history", " ", "안녕", "/history", "/exit"]):
                with redirect_stdout(output):
                    run_chat(graph, "first")

            # 검증 ← 기록 명령과 빈 입력은 모델을 호출하지 않음
            self.assertEqual(len(self.calls), 1)
            self.assertIn("저장된 대화가 없습니다.", output.getvalue())
            self.assertIn("답변> 응답: 안녕", output.getvalue())
            self.assertIn("human> 안녕", output.getvalue())
            self.assertIn("ai> 응답: 안녕", output.getvalue())


# 직접 실행할 경우 unittest 실행
if __name__ == "__main__":
    unittest.main()
