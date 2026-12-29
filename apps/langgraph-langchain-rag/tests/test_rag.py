"""실제 OpenAI API 없이 문서 검색과 그래프 흐름을 테스트한다."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langgraph_langchain_rag.rag import build_graph, build_index


class FakeEmbeddings(Embeddings):
    def embed_query(self, text):
        # if 배송 텍스트이면: 첫 축 벡터 반환
        if "배송" in text:
            return [1.0, 0.0, 0.0]
        # else if 환불 텍스트이면: 두 번째 축 벡터 반환
        if "환불" in text:
            return [0.0, 1.0, 0.0]
        # else: 세 번째 축 벡터 반환
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts):
        # 반환 ← 같은 규칙으로 문서마다 가짜 임베딩 생성
        return [self.embed_query(text) for text in texts]


class RagTest(unittest.TestCase):
    def test_retrieve_and_generate(self):
        # 임시 테스트 폴더 생성 (종료 후 삭제)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            # 가짜 문서 ← 배송, 환불, 적립금 정책 파일 작성
            (path / "delivery.txt").write_text("배송비는 3500원", encoding="utf-8")
            (path / "refund.md").write_text("환불은 10일 이내", encoding="utf-8")
            (path / "points.txt").write_text("적립금은 2%", encoding="utf-8")
            # store ← 가짜 임베딩으로 데이터 인덱싱
            store = build_index(path, FakeEmbeddings())

            def fake_model(prompt):
                # 검증 ← 모델 호출 시 프롬프트에 검색 원문 및 질문 포함
                self.assertIn("배송비는 3500원", prompt.to_string())
                self.assertIn("배송비가 얼마야?", prompt.to_string())
                # 반환 ← 실제 API 대신 고정 답변 메시지
                return AIMessage(content="배송비는 3500원입니다.")

            # graph ← 저장소와 가짜 모델로 구성
            graph = build_graph(store, RunnableLambda(fake_model))
            # result ← 배송비 질문을 그래프로 실행
            result = graph.invoke({"question": "배송비가 얼마야?"})

            # 검증 ← 첫 검색 결과 출처, 문서 개수 2개, 최종 답변 일치
            self.assertEqual(result["context"][0].metadata["source"], "delivery.txt")
            self.assertEqual(len(result["context"]), 2)
            self.assertEqual(result["answer"], "배송비는 3500원입니다.")

    def test_empty_documents(self):
        # 임시 빈 폴더 생성
        with tempfile.TemporaryDirectory() as directory:
            # 검증 ← 빈 문서 폴더를 인덱싱할 때 ValueError 발생
            with self.assertRaises(ValueError):
                build_index(Path(directory), FakeEmbeddings())


if __name__ == "__main__":
    unittest.main()
