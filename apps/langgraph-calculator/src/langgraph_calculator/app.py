"""터미널에서 실행하는 계산 에이전트의 시작점."""

import os

from openai import OpenAI

from langgraph_calculator.agent import ask, build_graph
from langgraph_calculator.cli import run_chat


def main() -> None:
    # SDK가 환경 변수 OPENAI_API_KEY를 읽는다. API 키를 코드에 넣지 않는다.
    # OPENAI_MODEL을 지정하지 않으면 기본 모델을 사용한다.
    with OpenAI() as client:
        model = os.getenv("OPENAI_MODEL", "gpt-4.1-mini")
        graph = build_graph(client, model)

        # 그래프는 한 번만 만들고, 질문을 입력할 때마다 새로 실행한다.
        run_chat(lambda question: ask(graph, question))


if __name__ == "__main__":
    main()
