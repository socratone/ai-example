"""터미널에서 실행하는 ChromaDB RAG 학습 앱."""

import argparse
import os
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph_langchain_chroma_rag.rag import build_graph, build_index


def main() -> None:
    # 실행 옵션 정의 ← 문서 폴더(기본: sample_docs), DB 폴더(기본: .chroma-rag)
    parser = argparse.ArgumentParser(description="텍스트 문서에 질문하는 ChromaDB RAG 예제")
    parser.add_argument(
        "directory", nargs="?", type=Path,
        default=Path(__file__).with_name("sample_docs"),
        help=".txt 또는 .md 문서가 있는 폴더",
    )
    parser.add_argument("--db-dir", type=Path, default=Path(".chroma-rag"),
                        help="ChromaDB를 저장할 로컬 폴더")
    # args ← 터미널에서 입력한 옵션 또는 기본값
    args = parser.parse_args()

    # 임베딩 모델 ← 문서와 질문을 벡터로 변환하는 OpenAI 모델
    # API 키는 환경 변수 OPENAI_API_KEY에서 자동으로 읽는다.
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    # 답변 모델 ← OPENAI_MODEL 환경 변수의 모델, 없으면 gpt-4.1-mini
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))

    # DB 저장 위치 출력
    print(f"ChromaDB 인덱스를 준비합니다: {args.db_dir.resolve()}")
    # vector_store ← 문서를 인덱싱하거나 기존 ChromaDB 인덱스를 재사용
    # graph ← vector_store와 답변 모델을 연결한 RAG 그래프 (시작 시 한 번만 생성)
    graph = build_graph(build_index(args.directory, embeddings, args.db_dir), model)

    # 종료할 때까지 질문을 반복 처리
    while True:
        # question ← 사용자 입력에서 앞뒤 공백 제거
        # 입력 스트림 종료 또는 Ctrl+C이면 반복 종료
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

        # result ← 그래프 실행(질문 → 문서 검색 → 답변 생성)
        # 매 질문마다 새 상태를 전달하므로 대화 기록은 유지하지 않는다.
        result = graph.invoke({"question": question})
        # 검색 결과 제목 출력
        print("\n[검색된 문서]")
        # for 검색된 각 문서: 출처 파일명과 원문 출력
        for doc in result["context"]:
            print(f"- {doc.metadata['source']}: {doc.page_content}")
        # 최종 답변 출력
        print(f"\n답변> {result['answer']}\n")


# 이 파일을 직접 실행한 경우에만 main 실행
if __name__ == "__main__":
    main()
