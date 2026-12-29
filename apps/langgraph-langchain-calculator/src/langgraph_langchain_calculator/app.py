"""터미널에서 실행하는 LangGraph + LangChain 계산기의 시작점."""

import os

from langchain_openai import ChatOpenAI

from langgraph_langchain_calculator.agent import ask, build_graph
from langgraph_langchain_calculator.cli import run_chat


def main() -> None:
    # model ← OPENAI_MODEL 또는 gpt-4.1-mini로 ChatOpenAI 생성 (키는 OPENAI_API_KEY에서 읽음)
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    # graph ← LangChain 모델과 계산 도구를 연결한 그래프 (한 번 생성)
    graph = build_graph(model)

    # 질문 반복 처리 ← 매 질문마다 ask로 그래프 실행
    run_chat(lambda question: ask(graph, question))


# 직접 실행할 때 main 호출
if __name__ == "__main__":
    main()
