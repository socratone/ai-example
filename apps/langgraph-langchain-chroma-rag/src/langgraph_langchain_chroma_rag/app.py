"""터미널에서 실행하는 ChromaDB RAG 학습 앱."""

import argparse
import os
from pathlib import Path

from langchain_openai import ChatOpenAI, OpenAIEmbeddings

from langgraph_langchain_chroma_rag.rag import build_graph, build_index


def main() -> None:
    parser = argparse.ArgumentParser(description="텍스트 문서에 질문하는 ChromaDB RAG 예제")
    parser.add_argument(
        "directory", nargs="?", type=Path,
        default=Path(__file__).with_name("sample_docs"),
        help=".txt 또는 .md 문서가 있는 폴더",
    )
    parser.add_argument("--db-dir", type=Path, default=Path(".chroma-rag"),
                        help="ChromaDB를 저장할 로컬 폴더")
    args = parser.parse_args()

    # OPENAI_API_KEY는 환경 변수에서 자동으로 읽는다.
    embeddings = OpenAIEmbeddings(model="text-embedding-3-small")
    model = ChatOpenAI(model=os.getenv("OPENAI_MODEL", "gpt-4.1-mini"))

    # 인덱싱과 그래프 생성은 앱 시작 시 한 번만 수행한다.
    print(f"ChromaDB 인덱스를 준비합니다: {args.db_dir.resolve()}")
    graph = build_graph(build_index(args.directory, embeddings, args.db_dir), model)

    while True:
        try:
            question = input("질문> ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if question == "/exit":
            break
        if not question:
            continue

        # 질문마다 독립적인 상태로 실행한다. 이전 질문은 저장하지 않는다.
        result = graph.invoke({"question": question})
        print("\n[검색된 문서]")
        for doc in result["context"]:
            print(f"- {doc.metadata['source']}: {doc.page_content}")
        print(f"\n답변> {result['answer']}\n")


if __name__ == "__main__":
    main()
