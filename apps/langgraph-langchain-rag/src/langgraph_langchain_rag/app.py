"""터미널에서 실행하는 RAG 학습 앱."""

import argparse
import os
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph_langchain_rag.rag import build_graph, build_index


def main() -> None:
    # 실행 옵션 정의 ← 문서 폴더 (기본: sample_docs)
    parser = argparse.ArgumentParser(description="텍스트 문서에 질문하는 RAG 예제")
    parser.add_argument(
        "directory", nargs="?", type=Path,
        default=Path(__file__).with_name("sample_docs"),
        help=".txt 또는 .md 문서가 있는 폴더",
    )
    # args ← 입력한 옵션 또는 기본값
    args = parser.parse_args()

    # embeddings ← 문서와 질문을 벡터로 변환하는 OpenAI 모델 (키는 환경 변수에서 자동 로드)
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # model ← OPENAI_MODEL 환경 변수 또는 gpt-4.1-mini
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))

    # 문서 인덱싱 시작 안내
    print("문서를 인덱싱합니다.")
    # vector_store ← 시작 시 문서를 메모리에 인덱싱
    # graph ← vector_store와 답변 모델을 연결 (한 번 생성)
    graph = build_graph(build_index(args.directory, embeddings), model)

    # 종료할 때까지 질문 반복 처리
    while True:
        # question ← 입력에서 앞뒤 공백 제거
        try:
            question = input("질문> ").strip()
        # if 입력 종료 또는 Ctrl+C: 반복 종료
        except (EOFError, KeyboardInterrupt):
            print()
            break
        # if 종료 명령이면: 반복 종료
        if question == "/exit":
            break
        # if 빈 질문이면: 다음 입력으로 이동
        if not question:
            continue

        # result ← 새 상태로 그래프 실행 (질문 → 검색 → 답변)
        result = graph.invoke({"question": question})
        # 검색 결과 제목 출력
        print("\n[검색된 문서]")
        # for 검색된 문서: 출처와 원문 출력
        for doc in result["context"]:
            print(f"- {doc.metadata['source']}: {doc.page_content}")
        # 최종 답변 출력
        print(f"\n답변> {result['answer']}\n")


# 직접 실행할 때 main 호출
if __name__ == "__main__":
    main()
