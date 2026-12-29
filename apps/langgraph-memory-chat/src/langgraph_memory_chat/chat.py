"""대화 상태와 답변 생성 그래프."""

from langchain_core.messages import SystemMessage
from langgraph.checkpoint.base import BaseCheckpointSaver
from langgraph.graph import END, START, MessagesState, StateGraph


def build_graph(model, checkpointer: BaseCheckpointSaver):
    def generate(state: MessagesState):
        # messages ← 시스템 지침 + 복원된 대화 기록 + 이번 사용자 질문
        # 시스템 지침은 모델에만 전달하고 대화 상태에 저장하지 않는다.
        messages = [
            SystemMessage(content="이전 대화의 문맥을 참고하여 한국어로 답하세요."),
            *state["messages"],
        ]
        # answer ← 전체 메시지 목록을 모델에 전달하여 AIMessage 생성
        answer = model.invoke(messages)

        # 반환 ← 새 답변만 반환 (MessagesState의 add_messages가 기존 목록에 병합)
        return {"messages": [answer]}

    # graph ← MessagesState를 공유하는 그래프
    # MessagesState는 메시지 ID를 기준으로 기존 메시지를 유지·병합한다.
    graph = StateGraph(MessagesState)
    # 노드 등록 ← generate(답변 생성)
    graph.add_node("generate", generate)
    # 실행 순서 ← START → generate → END
    graph.add_edge(START, "generate")
    graph.add_edge("generate", END)

    # 반환 ← 체크포인터가 연결된 실행 가능한 그래프
    # invoke 시 thread_id에 맞는 상태를 읽고 실행 단계의 체크포인트를 저장한다.
    return graph.compile(checkpointer=checkpointer)
