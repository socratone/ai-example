"""실제 OpenAI API 없이 문서 검색과 그래프 흐름을 테스트한다."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langgraph_langchain_chroma_rag.rag import build_graph, build_index


class FakeEmbeddings(Embeddings):
    # 테스트에서는 특정 단어에 따라 단순한 벡터를 반환한다.
    def __init__(self):
        self.document_calls = 0

    def embed_query(self, text):
        # 의사코드: 배송이면 첫 번째 축, 환불이면 두 번째 축, 그 외는 세 번째 축 반환.
        # 같은 주제의 문서와 질문이 동일한 벡터를 갖게 하여 검색 결과를 예측 가능하게 한다.
        if "배송" in text:
            return [1.0, 0.0, 0.0]
        if "환불" in text:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts):
        self.document_calls += 1
        return [self.embed_query(text) for text in texts]


class RagTest(unittest.TestCase):
    def test_retrieve_and_generate(self):
        # 의사코드: 테스트 문서 작성 → 인덱싱 → 가짜 LLM으로 그래프 실행
        # → 프롬프트에 질문과 원문이 포함됐는지 확인
        # → 검색된 문서의 순서·개수와 최종 답변 검증
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "delivery.txt").write_text("배송비는 3500원", encoding="utf-8")
            (path / "refund.md").write_text("환불은 10일 이내", encoding="utf-8")
            (path / "points.txt").write_text("적립금은 2%", encoding="utf-8")
            store = build_index(path, FakeEmbeddings(), path / "db")

            def fake_model(prompt):
                # 모델을 호출하기 직전 실제 검색 결과가 포함되었는지 확인한다.
                self.assertIn("배송비는 3500원", prompt.to_string())
                self.assertIn("배송비가 얼마야?", prompt.to_string())
                return AIMessage(content="배송비는 3500원입니다.")

            graph = build_graph(store, RunnableLambda(fake_model))
            result = graph.invoke({"question": "배송비가 얼마야?"})

            self.assertEqual(result["context"][0].metadata["source"], "delivery.txt")
            self.assertEqual(len(result["context"]), 2)
            self.assertEqual(result["answer"], "배송비는 3500원입니다.")

    def test_empty_documents(self):
        # 의사코드: 빈 폴더에서 인덱싱 시도 → ValueError 발생 여부 검증
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                build_index(Path(directory), FakeEmbeddings(), Path(directory) / "db")

    def test_reopen_index_and_update_documents(self):
        # 의사코드: 첫 인덱싱 → DB 파일 생성 및 임베딩 호출 확인
        # → 동일 문서로 DB 다시 열기 → 문서 임베딩 호출 0회 및 검색 결과 확인
        # → 문서 수정 후 다시 인덱싱 → 임베딩 재생성 및 새 원문 검색 확인
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            document = path / "delivery.txt"
            document.write_text("배송비는 3500원", encoding="utf-8")
            db_dir = path / "db"
            embeddings = FakeEmbeddings()

            first = build_index(path, embeddings, db_dir)
            self.assertTrue((db_dir / "chroma.sqlite3").is_file())
            self.assertGreater(embeddings.document_calls, 0)

            # 동일한 디스크 DB를 다시 열면 기존 임베딩이 재사용된다.
            reopened_embeddings = FakeEmbeddings()
            reopened = build_index(path, reopened_embeddings, db_dir)
            self.assertEqual(reopened_embeddings.document_calls, 0)
            self.assertEqual(reopened.get()["ids"], first.get()["ids"])
            self.assertEqual(reopened.similarity_search("배송비", k=1)[0].page_content,
                             "배송비는 3500원")

            # 문서를 변경하면 이전 컬렉션과 섞이지 않는다.
            document.write_text("배송비는 5000원", encoding="utf-8")
            updated = build_index(path, reopened_embeddings, db_dir)
            self.assertGreater(reopened_embeddings.document_calls, 0)
            self.assertEqual(updated.similarity_search("배송비", k=1)[0].page_content,
                             "배송비는 5000원")


if __name__ == "__main__":
    unittest.main()
