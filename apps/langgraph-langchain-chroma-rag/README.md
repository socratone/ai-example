# LangGraph + LangChain + ChromaDB RAG

RAG(Retrieval-Augmented Generation)의 기본 흐름을 학습하는 터미널 앱입니다.
가상의 상점 정책 문서에서 근거를 검색하고 OpenAI 모델에 전달합니다.

## 실행

저장소 루트에서 실행합니다. Python 3.12, uv, OpenAI API 키가 필요합니다.
Modal 계정, Docker, 별도 ChromaDB 서버는 필요하지 않습니다. 로컬 디스크에 저장합니다.

```sh
uv sync --package langgraph-langchain-chroma-rag
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-langchain-chroma-rag python -m langgraph_langchain_chroma_rag.app
```

예시 질문:

- 얼마 이상 주문하면 배송비가 무료야?
- 상품을 받은 뒤 며칠 이내 반품할 수 있어?
- 적립금은 언제까지 사용할 수 있어?
- 상점의 대표 이름은 뭐야? (문서에 없는 질문)

검색된 원문과 파일명, 생성된 답변이 함께 출력됩니다. /exit로 종료합니다.

직접 준비한 UTF-8 .txt 또는 .md 문서 폴더도 지정할 수 있습니다.

```sh
uv run --package langgraph-langchain-chroma-rag python -m langgraph_langchain_chroma_rag.app ./my-docs
```

지정한 폴더의 바로 아래 파일만 읽습니다. 기본 모델은 gpt-4.1-mini이며
OPENAI_MODEL 환경 변수로 변경할 수 있습니다. 문서와 질문은 임베딩 API에,
검색된 문서와 질문은 생성 API에 전송되므로 민감한 문서는 사용하지 마세요.

## 기존 RAG 앱과의 차이

기존 [RAG 앱](../langgraph-langchain-rag/README.md)의 검색, 생성, 그래프, 샘플 문서는 그대로 유지합니다.
벡터 저장소만 InMemoryVectorStore에서 langchain-chroma의 Chroma로 변경합니다.

```python
store = Chroma(
    collection_name=collection_name,
    embedding_function=embeddings,
    persist_directory=str(db_dir),
    collection_configuration={"hnsw": {"space": "cosine"}},
)
store.add_documents(chunks)  # 새 문서의 임베딩을 생성해 저장
```

기본 저장 위치는 실행 디렉터리의 `.chroma-rag/`입니다. 다른 경로를 지정할 수 있습니다.

```sh
uv run --package langgraph-langchain-chroma-rag python -m langgraph_langchain_chroma_rag.app ./my-docs --db-dir ./.chroma-rag
```

문서 조각과 임베딩 모델 이름의 해시로 컬렉션을 구분합니다. 동일한 문서는 재실행 시
기존 임베딩을 재사용하고, 문서 변경 시에는 새 컬렉션에 인덱싱합니다.
이전 컬렉션은 자동 삭제하지 않으므로 디스크 공간을 차지할 수 있습니다.
전체 인덱스를 초기화하려면 앱을 종료한 뒤 해당 DB 폴더를 삭제하세요.
문서 임베딩을 재사용하더라도 질문 임베딩 및 생성 모델의 API 호출은 발생합니다.

## 코드 읽는 순서

1. rag.py의 build_index: Document -> TextSplitter -> Embeddings -> ChromaDB.
2. rag.py의 build_graph: retrieve -> generate 두 노드 및 State 정의.
3. app.py: 모델과 그래프를 생성하고 질문마다 invoke 호출.

```mermaid
flowchart LR
    START --> retrieve --> generate --> END
```

앱 시작 시 문서를 최대 300자 단위(50자 겹침)로 분할하고 필요한 임베딩만 생성해 저장합니다.
질문이 들어오면 Retriever가 유사한 문서 조각 최대 2개를 찾습니다.
프롬프트, 모델, 출력 파서를 LCEL의 파이프 연산자(|)로 연결합니다.
LangChain은 임베딩, 검색, 프롬프트, 모델 호출의 반복 코드를 처리하고,
LangGraph는 노드 실행과 상태 전달을 담당합니다.

기본 2-Step RAG는 질문마다 검색과 생성을 한 번씩 수행합니다.
유사도 검색은 관련 문서가 없어도 결과를 반환할 수 있습니다. 프롬프트로 근거 부족을
알리도록 요청하지만 환각을 완전히 방지하지는 않습니다. 유사도 임계값, 재검색,
리랭킹, 대화 기록은 학습 범위를 줄이기 위해 제외했습니다.
ChromaDB 인덱스는 앱 종료 후에도 디스크에 남습니다. API 비용이 발생할 수 있습니다.

## 테스트

```sh
uv run --package langgraph-langchain-chroma-rag python -m unittest discover -s apps/langgraph-langchain-chroma-rag/tests
```

가짜 임베딩과 모델로 검색 순서, 상태 전달, 프롬프트, 빈 문서 오류 및 로컬 ChromaDB 재사용과 문서 변경을 확인합니다.
OpenAI API 키는 테스트에 필요하지 않습니다.
