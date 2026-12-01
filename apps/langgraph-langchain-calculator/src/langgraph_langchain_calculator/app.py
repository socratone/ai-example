"""터미널에서 실행하는 LangGraph + LangChain 계산기의 시작점."""

import os

from langchain_openai import ChatOpenAI

from langgraph_langchain_calculator.agent import ask, build_graph
from langgraph_langchain_calculator.cli import run_chat


def main() -> None:
    # ChatOpenAI는 OPENAI_API_KEY를 환경 변수에서 읽는다.
    # 기존 예제와 같은 OpenAI 모델을 사용하되 호출 코드를 LangChain에 맡긴다.
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    graph = build_graph(model)

    # 그래프는 한 번 생성하고 질문마다 새로 실행한다.
    run_chat(lambda question: ask(graph, question))


if __name__ == "__main__":
    main()
