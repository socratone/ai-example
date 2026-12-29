"""터미널에서 실행하는 계산 에이전트의 시작점."""

import os

from openai import OpenAI

from langgraph_calculator.agent import ask, build_graph
from langgraph_calculator.cli import run_chat


def main() -> None:
    # client ← OPENAI_API_KEY 환경 변수로 SDK 클라이언트 생성, 작업 후 정리
    with OpenAI() as client:
        # model ← OPENAI_MODEL 환경 변수 또는 gpt-4.1-mini
        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        # graph ← SDK 클라이언트와 모델을 연결한 그래프 (한 번 생성)
        graph = build_graph(client, model)

        # 질문 반복 처리 ← 매 질문마다 ask로 그래프 실행
        run_chat(lambda question: ask(graph, question))


# 직접 실행할 때 main 호출
if __name__ == "__main__":
    main()
