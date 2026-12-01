"""OpenAI SDK와 LangGraph로 계산 도구를 호출하는 에이전트 예제."""

import json
from typing import TypedDict

from openai import OpenAI
from langgraph.graph import END, START, StateGraph

from langgraph_calculator.calculator import evaluate


# OpenAI에 전달할 도구 설명서(JSON Schema). Python 함수 자체를 보내는 것은 아니다.
TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "calculate",
            "description": "괄호와 소수를 포함한 사칙연산 수식을 계산합니다.",
            "parameters": {
                "type": "object",
                "properties": {"expression": {"type": "string"}},
                "required": ["expression"],
                "additionalProperties": False,
            },
            "strict": True,
        },
    }
]

SYSTEM_PROMPT = (
    "한국어로 간결하게 답하세요. 계산이 필요한 질문에는 반드시 calculate 도구를 "
    "사용하고, 도구가 반환한 값을 바꾸지 마세요. 계산 오류가 나면 이유를 설명하세요."
)


class State(TypedDict):
    # 그래프의 노드들이 공유하는 데이터. OpenAI API의 메시지 형식을 그대로 사용한다.
    # reducer를 지정하지 않았으므로 노드가 반환한 messages가 기존 목록을 대체한다.
    messages: list[dict]


def calculate(expression: str) -> str:
    # 실제 계산은 LLM이 아니라 로컬 Python 함수가 수행한다.
    # 오류 역시 문자열로 반환해 모델이 사용자에게 설명할 수 있게 한다.
    try:
        return evaluate(expression)
    except ValueError as exc:
        return f"계산 오류: {exc}"


def build_graph(client: OpenAI, model: str = "gpt-4.1-mini"):
    """LLM 노드와 계산 노드를 연결한 그래프를 만든다."""

    def call_model(state: State) -> State:
        # OpenAI SDK로 지금까지의 메시지와 사용 가능한 도구를 전달한다.
        response = client.chat.completions.create(
            model=model,
            messages=state["messages"],
            tools=TOOLS,
        )
        # SDK의 응답 객체를 다음 API 요청에 쓸 메시지 딕셔너리로 변환한다.
        message = response.choices[0].message.model_dump(
            include={"role", "content", "tool_calls"},
            exclude_none=True,
        )
        return {"messages": state["messages"] + [message]}

    def run_tools(state: State) -> State:
        # LLM은 도구를 실행하지 않고 호출 이름과 JSON 문자열 형태의 인자를 반환한다.
        # 모델이 한 번에 여러 도구를 요청할 수도 있으므로 각각 처리한다.
        tool_messages = []
        for call in state["messages"][-1]["tool_calls"]:
            function = call["function"]
            try:
                if function["name"] != "calculate":
                    raise ValueError("지원하지 않는 도구입니다.")
                args = json.loads(function["arguments"])
                result = calculate(args["expression"])
            except (ValueError, KeyError, TypeError) as exc:
                result = f"계산 오류: {exc}"

            # tool_call_id로 어떤 도구 요청의 결과인지 LLM에 알려 준다.
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })

        return {"messages": state["messages"] + tool_messages}

    def next_node(state: State) -> str:
        # 조건 분기: 도구 요청이 있으면 계산하고, 없으면 최종 답변이므로 종료한다.
        return "tools" if state["messages"][-1].get("tool_calls") else END

    # Node는 작업 함수, Edge는 다음에 실행할 작업을 나타낸다.
    graph = StateGraph(State)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", next_node, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")  # 계산 결과를 읽고 답하도록 LLM으로 돌아간다.
    return graph.compile()  # 실행 가능한 그래프로 변환한다.


def ask(graph, question: str) -> str:
    # 질문마다 새 메시지 목록을 만들므로 이전 질문의 대화 기록은 남지 않는다.
    result = graph.invoke(
        {"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]},
        config={"recursion_limit": 8},  # 도구 호출이 무한히 반복되는 것을 방지한다.
    )
    answer = result["messages"][-1].get("content")
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("모델이 텍스트 답변을 반환하지 않았습니다.")
    return answer.strip()
