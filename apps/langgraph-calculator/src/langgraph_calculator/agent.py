"""OpenAI SDK와 LangGraph로 계산 도구를 호출하는 에이전트 예제."""

import json
from typing import TypedDict

from openai import OpenAI
from langgraph.graph import END, START, StateGraph

from langgraph_calculator.calculator import evaluate


# TOOLS ← 모델에 전달할 calculate 도구의 JSON Schema (실행 함수 자체는 보내지 않음)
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

# 시스템 지침 ← 계산은 도구 사용, 결과 변경 금지, 오류는 설명
SYSTEM_PROMPT = (
    "한국어로 간결하게 답하세요. 계산이 필요한 질문에는 반드시 calculate 도구를 "
    "사용하고, 도구가 반환한 값을 바꾸지 마세요. 계산 오류가 나면 이유를 설명하세요."
)


class State(TypedDict):
    # messages ← OpenAI 메시지 목록 (reducer가 없어 노드 반환값으로 기존 목록 대체)
    messages: list[dict]


def calculate(expression: str) -> str:
    # 반환 ← 로컬 evaluate 함수로 수식 계산 (LLM이 계산하지 않음)
    try:
        return evaluate(expression)
    # if 계산 실패: 모델이 설명할 수 있도록 오류 문자열 반환
    except ValueError as exc:
        return f"계산 오류: {exc}"


def build_graph(client: OpenAI, model: str = "gpt-4.1-mini"):
    """LLM 노드와 계산 노드를 연결한 그래프를 만든다."""

    def call_model(state: State) -> State:
        # response ← OpenAI API에 모델, 누적 메시지, 도구 스키마를 전달
        response = client.chat.completions.create(
            model=model,
            messages=state["messages"],
            tools=TOOLS,
        )
        # message ← 첫 번째 응답을 role·content·tool_calls 딕셔너리로 변환 (None 제외)
        message = response.choices[0].message.model_dump(
            include={"role", "content", "tool_calls"},
            exclude_none=True,
        )
        # 반환 ← 기존 메시지에 모델 응답을 추가한 새 목록
        return {"messages": state["messages"] + [message]}

    def run_tools(state: State) -> State:
        # tool_messages ← 빈 도구 결과 목록
        tool_messages = []
        # for 마지막 모델 응답에 포함된 각 도구 호출:
        for call in state["messages"][-1]["tool_calls"]:
            # function ← 도구 이름과 JSON 문자열 인자 정보
            function = call["function"]
            try:
                # if calculate 이외의 도구를 요청하면: 오류
                if function["name"] != "calculate":
                    raise ValueError("지원하지 않는 도구입니다.")
                # args ← 모델이 반환한 JSON 인자 문자열 파싱
                args = json.loads(function["arguments"])
                # result ← 인자의 expression으로 로컬 계산 함수 실행
                result = calculate(args["expression"])
            # if 지원하지 않는 도구·인자·계산 처리 오류: 오류 문자열로 변환
            except (ValueError, KeyError, TypeError) as exc:
                result = f"계산 오류: {exc}"

            # 도구 결과 추가 ← 요청 ID, tool 역할, 계산 결과를 메시지에 저장
            tool_messages.append({
                "role": "tool",
                "tool_call_id": call["id"],
                "content": result,
            })

        # 반환 ← 누적 메시지에 모든 도구 결과를 추가
        return {"messages": state["messages"] + tool_messages}

    def next_node(state: State) -> str:
        # if 마지막 모델 응답에 도구 요청이 있으면 tools로, 아니면 END로 분기
        return "tools" if state["messages"][-1].get("tool_calls") else END

    # graph ← State를 공유하는 LangGraph 정의
    graph = StateGraph(State)
    # 노드 등록 ← model(LLM 호출), tools(도구 실행)
    graph.add_node("model", call_model)
    graph.add_node("tools", run_tools)
    # 시작 → model 노드 실행
    graph.add_edge(START, "model")
    # model 이후 도구 요청 여부에 따라 tools 또는 END로 이동
    graph.add_conditional_edges("model", next_node, {"tools": "tools", END: END})
    # tools → model: 계산 결과를 읽고 답변하거나 추가 도구를 요청
    graph.add_edge("tools", "model")
    # 반환 ← 실행 가능한 그래프
    return graph.compile()


def ask(graph, question: str) -> str:
    # result ← 시스템 지침과 새 질문으로 그래프 실행 (이전 대화 없음, 재귀 한도 8)
    result = graph.invoke(
        {"messages": [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": question},
        ]},
        config={"recursion_limit": 8},
    )
    # answer ← 최종 메시지의 텍스트 내용
    answer = result["messages"][-1].get("content")
    # if 비어 있거나 문자열이 아니면: 오류
    if not isinstance(answer, str) or not answer.strip():
        raise RuntimeError("모델이 텍스트 답변을 반환하지 않았습니다.")
    # 반환 ← 앞뒤 공백을 제거한 답변
    return answer.strip()
