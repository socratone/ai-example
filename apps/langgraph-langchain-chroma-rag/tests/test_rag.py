"""실제 OpenAI API 없이 문서 검색과 그래프 흐름을 테스트한다."""

import tempfile
import unittest
from pathlib import Path

from langchain_core.embeddings import Embeddings
from langchain_core.messages import AIMessage
from langchain_core.runnables import RunnableLambda

from langgraph_langchain_chroma_rag.rag import build_graph, build_index


class FakeEmbeddings(Embeddings):
    def __init__(self):
        # 문서 임베딩 호출 횟수 ← 0 (재임베딩 여부를 검증하는 카운터)
        self.document_calls = 0

    def embed_query(self, text):
        # if 배송 관련 텍스트이면: 첫 번째 축의 고정 벡터 반환
        if "배송" in text:
            return [1.0, 0.0, 0.0]
        # else if 환불 관련 텍스트이면: 두 번째 축의 고정 벡터 반환
        if "환불" in text:
            return [0.0, 1.0, 0.0]
        # else: 세 번째 축의 고정 벡터 반환
        return [0.0, 0.0, 1.0]

    def embed_documents(self, texts):
        # 문서 임베딩 호출 횟수 ← 기존 횟수 + 1
        self.document_calls += 1
        # 반환 ← 각 문서에 질문과 동일한 벡터 변환 규칙을 적용한 벡터 목록
        return [self.embed_query(text) for text in texts]


class RagTest(unittest.TestCase):
    def test_retrieve_and_generate(self):
        # 임시 테스트 폴더 생성 (테스트 종료 시 자동 삭제)
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            # 테스트 원문 ← 배송, 환불, 적립금 정책 파일을 각각 생성
            (path / "delivery.txt").write_text("배송비는 3500원", encoding="utf-8")
            (path / "refund.md").write_text("환불은 10일 이내", encoding="utf-8")
            (path / "points.txt").write_text("적립금은 2%", encoding="utf-8")
            # store ← 가짜 임베딩으로 테스트 문서를 ChromaDB에 인덱싱
            store = build_index(path, FakeEmbeddings(), path / "db")

            def fake_model(prompt):
                # 검증 ← 모델에 전달된 프롬프트에 검색 원문과 질문이 포함되는지 확인
                self.assertIn("배송비는 3500원", prompt.to_string())
                self.assertIn("배송비가 얼마야?", prompt.to_string())
                # 반환 ← 실제 API 대신 미리 정한 답변 메시지
                return AIMessage(content="배송비는 3500원입니다.")

            # graph ← 저장소와 가짜 모델을 연결한 RAG 그래프
            graph = build_graph(store, RunnableLambda(fake_model))
            # result ← 배송비 질문을 입력하여 검색과 답변 생성 실행
            result = graph.invoke({"question": "배송비가 얼마야?"})

            # 검증 ← 첫 검색 결과 출처, 문서 개수 2개, 답변 문자열이 기대값과 일치
            self.assertEqual(result["context"][0].metadata["source"], "delivery.txt")
            self.assertEqual(len(result["context"]), 2)
            self.assertEqual(result["answer"], "배송비는 3500원입니다.")

    def test_empty_documents(self):
        # 임시 빈 폴더 생성
        with tempfile.TemporaryDirectory() as directory:
            # 검증 ← 빈 폴더를 인덱싱하면 ValueError 발생
            with self.assertRaises(ValueError):
                build_index(Path(directory), FakeEmbeddings(), Path(directory) / "db")

    def test_reopen_index_and_update_documents(self):
        # 임시 테스트 폴더 생성
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory)
            # 테스트 문서와 DB 경로, 호출 횟수를 기록할 가짜 임베딩 준비
            document = path / "delivery.txt"
            document.write_text("배송비는 3500원", encoding="utf-8")
            db_dir = path / "db"
            embeddings = FakeEmbeddings()

            # first ← 최초 인덱싱 실행 후 벡터 저장소 반환
            first = build_index(path, embeddings, db_dir)
            # 검증 ← DB 파일이 생성되고 문서 임베딩이 호출됨
            self.assertTrue((db_dir / "chroma.sqlite3").is_file())
            self.assertGreater(embeddings.document_calls, 0)

            # reopened ← 새 임베딩 객체로 같은 문서와 DB를 다시 열기
            reopened_embeddings = FakeEmbeddings()
            reopened = build_index(path, reopened_embeddings, db_dir)
            # 검증 ← 재임베딩 0회, 저장된 ID와 검색 원문이 기존 인덱스와 일치
            self.assertEqual(reopened_embeddings.document_calls, 0)
            self.assertEqual(reopened.get()["ids"], first.get()["ids"])
            self.assertEqual(reopened.similarity_search("배송비", k=1)[0].page_content,
                             "배송비는 3500원")

            # 원문 변경 ← 배송비 3500원에서 5000원으로 수정
            document.write_text("배송비는 5000원", encoding="utf-8")
            # updated ← 수정 문서로 다시 인덱싱하여 새 컬렉션 사용
            updated = build_index(path, reopened_embeddings, db_dir)
            # 검증 ← 임베딩이 다시 호출되고 검색 결과에 수정된 원문이 반환됨
            self.assertGreater(reopened_embeddings.document_calls, 0)
            self.assertEqual(updated.similarity_search("배송비", k=1)[0].page_content,
                             "배송비는 5000원")


# 이 파일을 직접 실행할 때 unittest 실행
if __name__ == "__main__":
    unittest.main()
