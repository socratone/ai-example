"""LangChain으로 계산 도구를 호출하는 간단한 터미널 에이전트."""

import os

from langchain.agents import create_agent
from langchain.tools import tool
from langchain_openai import ChatOpenAI

from langchain_calculator.calculator import evaluate
from langchain_calculator.cli import run_chat


@tool
def calculate(expression: str) -> str:
    """괄호와 소수를 포함한 사칙연산 수식을 계산합니다."""
    # @tool은 함수 이름, 타입 힌트, docstring으로 도구 스키마를 자동 생성한다.
    # 실제 계산은 기존 예제와 같은 안전한 Python 수식 평가기로 수행한다.
    try:
        return evaluate(expression)
    except ValueError as exc:
        return f"계산 오류: {exc}"


def build_agent(model):
    # create_agent는 내부적으로 LangGraph의 모델/도구 노드와 반복 경로를 구성한다.
    # 도구 호출 JSON 파싱, 실행, 결과 메시지 추가 및 모델 재호출을 직접 작성하지 않는다.
    return create_agent(
        model=model,
        tools=[calculate],
        system_prompt=(
            "한국어로 간결하게 답하세요. 계산이 필요한 질문에는 반드시 calculate 도구를 "
            "사용하고, 도구가 반환한 값을 바꾸지 마세요. 계산 오류가 나면 이유를 설명하세요."
        ),
    )


def ask(agent, question: str) -> str:
    # 이전 질문은 전달하지 않는다. LangChain이 실행 중의 메시지 상태를 관리한다.
    result = agent.invoke(
        {"messages": [{"role": "user", "content": question}]},
        config={"recursion_limit": 8},  # 무한 도구 호출 방지
    )
    # LangChain이 반환한 마지막 AIMessage에서 최종 답변을 읽는다.
    answer = result["messages"][-1].content
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("모델이 텍스트 답변을 반환하지 않았습니다.")
    return answer.strip()


def main() -> None:
    # ChatOpenAI는 OPENAI_API_KEY를 환경 변수에서 읽고 OpenAI SDK를 감싼다.
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    agent = build_agent(model)
    # 에이전트는 한 번 만들고 질문마다 새 실행을 시작한다.
    run_chat(lambda question: ask(agent, question))


if __name__ == "__main__":
    main()
