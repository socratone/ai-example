"""LangGraph의 실행 흐름을 유지하면서 LangChain으로 반복 코드를 줄인 예제."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from langgraph_langchain_calculator.calculator import evaluate


@tool
def calculate(expression: str) -> str:
    """괄호와 소수를 포함한 사칙연산 수식을 계산합니다."""
    # LangChain은 함수 이름, 타입 힌트, docstring에서 도구 스키마를 생성한다.
    # 실제 계산은 기존과 동일한 Python 함수가 수행한다.
    try:
        return evaluate(expression)
    except ValueError as exc:
        return f"계산 오류: {exc}"


SYSTEM_PROMPT = (
    "한국어로 간결하게 답하세요. 계산이 필요한 질문에는 반드시 calculate 도구를 "
    "사용하고, 도구가 반환한 값을 바꾸지 마세요. 계산 오류가 나면 이유를 설명하세요."
)


def build_graph(model):
    # bind_tools는 도구 정보를 LLM에 전달하도록 설정한다. 실제 실행은 아직 하지 않는다.
    model_with_tools = model.bind_tools([calculate])

    def call_model(state: MessagesState):
        # ChatOpenAI가 API 요청, 응답 변환, 도구 호출 인자 파싱을 대신한다.
        response = model_with_tools.invoke(state["messages"])
        # MessagesState가 기존 메시지에 새 응답을 추가하므로 전체 목록을 반환할 필요 없다.
        return {"messages": [response]}

    def next_node(state: MessagesState) -> str:
        # 도구 요청이 있으면 tools로, 없으면 END로 이동한다. 분기는 직접 정의한다.
        return "tools" if state["messages"][-1].tool_calls else END

    # 그래프의 구조와 실행 순서는 기존 LangGraph 예제와 동일하다.
    graph = StateGraph(MessagesState)
    graph.add_node("model", call_model)
    # ToolNode는 도구 선택, 인자 전달, 실행, tool_call_id 연결 및 결과 메시지 생성을 처리한다.
    graph.add_node("tools", ToolNode([calculate], handle_tool_errors=True))
    graph.add_edge(START, "model")
    graph.add_conditional_edges("model", next_node, {"tools": "tools", END: END})
    graph.add_edge("tools", "model")  # 계산 결과를 읽도록 모델로 돌아간다.
    return graph.compile()


def ask(graph, question: str) -> str:
    # 매 질문마다 새로운 상태로 시작한다. 이전 질문은 저장하지 않는다.
    result = graph.invoke(
        {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]},
        config={"recursion_limit": 8},  # 무한 도구 호출 방지
    )
    answer = result["messages"][-1]
    if not isinstance(answer, AIMessage) or not isinstance(answer.content, str) or not answer.content.strip():
        raise RuntimeError("모델이 텍스트 답변을 반환하지 않았습니다.")
    return answer.content.strip()
