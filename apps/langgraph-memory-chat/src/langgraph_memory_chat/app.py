"""SQLite에 대화를 저장하는 터미널 채팅 앱."""

import argparse
import os
from pathlib import Path

from langchain_core.messages import HumanMessage
from langchain_openai import ChatOpenAI
from langgraph.checkpoint.sqlite import SqliteSaver

from langgraph_memory_chat.chat import build_graph


def run_chat(graph, thread_id: str) -> None:
    # config ← 같은 대화를 찾아 복원할 고유 식별자
    config = {"configurable": {"thread_id": thread_id}}
    # 사용자에게 현재 대화와 명령 안내
    print(f"대화: {thread_id} (/history: 기록, /exit: 종료)")

    # 종료할 때까지 입력 반복 처리
    while True:
        # question ← 사용자 입력에서 앞뒤 공백 제거
        # if 입력 종료 또는 Ctrl+C이면: 반복 종료
        try:
            question = input("질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break

        # if 종료 명령이면: 반복 종료
        if question == "/exit":
            break
        # if 빈 질문이면: 다음 입력으로 이동
        if not question:
            continue
        # if 기록 조회 명령이면: 현재 thread_id의 최신 상태를 읽어 출력
        # 모델을 호출하지 않고 SQLite의 체크포인트만 읽는다.
        if question == "/history":
            history = graph.get_state(config).values.get("messages", [])
            if not history:
                print("저장된 대화가 없습니다.")
            # for 저장된 각 메시지: 역할과 내용 출력
            for message in history:
                print(f"{message.type}> {message.content}")
            continue

        # result ← 이번 질문만 전달하여 그래프 실행
        # Checkpointer가 이전 상태를 복원하고 add_messages가 질문을 누적한다.
        result = graph.invoke({"messages": [HumanMessage(content=question)]}, config)
        # 최종 답변 출력 ← 누적 메시지 목록의 마지막 AIMessage
        print(f"답변> {result['messages'][-1].content}\n")


def main() -> None:
    # 실행 옵션 정의 ← 대화 식별자 및 로컬 SQLite DB 경로
    parser = argparse.ArgumentParser(description="대화를 기억하는 LangGraph 예제")
    parser.add_argument("--thread-id", default="default", help="대화를 구분하는 ID")
    parser.add_argument("--db-path", type=Path, default=Path(".memory-chat/chat.sqlite3"),
                        help="SQLite 체크포인트 파일 경로")
    # args ← 터미널에서 입력한 옵션 또는 기본값
    args = parser.parse_args()
    # thread_id ← 앞뒤 공백을 제거한 대화 식별자
    thread_id = args.thread_id.strip()
    # if 대화 식별자가 비어 있으면: 옵션 오류
    if not thread_id:
        parser.error("--thread-id는 비어 있을 수 없습니다.")

    # DB 상위 폴더가 없으면 생성
    args.db_path.parent.mkdir(parents=True, exist_ok=True)
    # model ← OPENAI_MODEL 환경 변수 또는 gpt-4.1-mini
    # API 키는 OPENAI_API_KEY에서 자동으로 읽는다.
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))
    # SQLite 연결 열기 → 체크포인터 생성 → 그래프 실행 → 종료 시 연결 닫기
    with SqliteSaver.from_conn_string(str(args.db_path)) as checkpointer:
        graph = build_graph(model, checkpointer)
        run_chat(graph, thread_id)


# 직접 실행할 경우 main 호출
if __name__ == "__main__":
    main()
