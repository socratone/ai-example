"""LangGraph의 실행 흐름을 유지하면서 LangChain으로 반복 코드를 줄인 예제."""

from langchain_core.messages import AIMessage, HumanMessage, SystemMessage
from langchain_core.tools import tool
from langgraph.graph import END, START, MessagesState, StateGraph
from langgraph.prebuilt import ToolNode

from langgraph_langchain_calculator.calculator import evaluate


# 도구 등록 ← 함수 이름, 타입 힌트, docstring으로 LangChain 도구 스키마 생성
@tool
def calculate(expression: str) -> str:
    """괄호와 소수를 포함한 사칙연산 수식을 계산합니다."""
    # 반환 ← 로컬 evaluate 함수로 수식 계산 (LLM이 직접 계산하지 않음)
    try:
        return evaluate(expression)
    # if 계산 실패: 오류 문자열 반환
    except ValueError as exc:
        return f"계산 오류: {exc}"


# 시스템 지침 ← 계산 도구 사용, 결과 변경 금지, 오류 설명
SYSTEM_PROMPT = (
    "한국어로 간결하게 답하세요. 계산이 필요한 질문에는 반드시 calculate 도구를 "
    "사용하고, 도구가 반환한 값을 바꾸지 마세요. 계산 오류가 나면 이유를 설명하세요."
)


def build_graph(model):
    # model_with_tools ← 모델에 calculate 도구 스키마 연결 (아직 도구 실행 안 함)
    model_with_tools = model.bind_tools([calculate])

    def call_model(state: MessagesState):
        # response ← 누적 메시지로 LLM 호출 (LangChain이 API 요청·응답 변환·도구 인자 파싱 처리)
        response = model_with_tools.invoke(state["messages"])
        # 반환 ← 새 응답만 전달 (MessagesState가 기존 메시지에 자동 병합)
        return {"messages": [response]}

    def next_node(state: MessagesState) -> str:
        # if 마지막 메시지에 도구 요청이 있으면 tools로, 아니면 END로 분기
        return "tools" if state["messages"][-1].tool_calls else END

    # graph ← MessagesState를 공유하는 LangGraph 정의
    graph = StateGraph(MessagesState)
    # model 노드 등록 ← LLM 호출 함수
    graph.add_node("model", call_model)
    # tools 노드 등록 ← 도구 선택 → 인자 전달 → 실행 → 요청 ID가 연결된 결과 메시지 생성
    # 도구 실행 오류는 ToolNode가 처리하도록 설정
    graph.add_node("tools", ToolNode([calculate], handle_tool_errors=True))
    # 시작 → model 노드 실행
    graph.add_edge(START, "model")
    # model 이후 도구 요청 여부에 따라 tools 또는 END로 이동
    graph.add_conditional_edges("model", next_node, {"tools": "tools", END: END})
    # tools → model: 계산 결과를 읽고 답변하거나 추가 도구 요청
    graph.add_edge("tools", "model")
    # 반환 ← 실행 가능한 그래프
    return graph.compile()


def ask(graph, question: str) -> str:
    # result ← 시스템 지침과 새 질문으로 그래프 실행 (이전 대화 없음, 재귀 한도 8)
    result = graph.invoke(
        {"messages": [SystemMessage(SYSTEM_PROMPT), HumanMessage(question)]},
        config={"recursion_limit": 8},
    )
    # answer ← 그래프의 마지막 메시지
    answer = result["messages"][-1]
    # if AIMessage가 아니거나 내용이 비어 있거나 문자열이 아니면: 오류
    if not isinstance(answer, AIMessage) or not isinstance(answer.content, str) or not answer.content.strip():
        raise RuntimeError("모델이 텍스트 답변을 반환하지 않았습니다.")
    # 반환 ← 앞뒤 공백을 제거한 답변 문자열
    return answer.content.strip()
