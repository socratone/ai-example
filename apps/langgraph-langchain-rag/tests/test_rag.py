"""실제 OpenAI API 없이 문서 검색과 그래프 흐름을 테스트한다."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langgraph_langchain_rag.rag import build_graph, build_index


class FakeEmbeddings(Embeddings):
    # 테스트에서는 특정 단어에 따라 단순한 벡터를 반환한다.
    def embed_query(self, text):
        if "배송" in text:
            return [1.0, 0.0, 0.0]
        if "환불" in text:
            return [0.0, 1.0, 0.0]
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts):
        return [self.embed_query(text) for text in texts]


class RagTest(unittest.TestCase):
    def test_retrieve_and_generate(self):
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            (path / "delivery.txt").write_text("배송비는 3500원", encoding="utf-8")
            (path / "refund.md").write_text("환불은 10일 이내", encoding="utf-8")
            (path / "points.txt").write_text("적립금은 2%", encoding="utf-8")
            store = build_index(path, FakeEmbeddings())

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
        with tempfile.TemporaryDirectory() as directory:
            with self.assertRaises(ValueError):
                build_index(Path(directory), FakeEmbeddings())


if __name__ == "__main__":
    unittest.main()
