# LangGraph + LangChain RAG

RAG(Retrieval-Augmented Generation)의 기본 흐름을 학습하는 터미널 앱입니다.
가상의 상점 정책 문서에서 근거를 검색하고 OpenAI 모델에 전달합니다.

## 실행

저장소 루트에서 실행합니다. Python 3.12, uv, OpenAI API 키가 필요합니다.
Modal 계정이나 외부 벡터 DB는 필요하지 않습니다.

```sh
uv sync --package langgraph-langchain-rag
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-langchain-rag python -m langgraph_langchain_rag.app
```

예시 질문:

- 얼마 이상 주문하면 배송비가 무료야?
- 상품을 받은 뒤 며칠 이내 반품할 수 있어?
- 적립금은 언제까지 사용할 수 있어?
- 상점의 대표 이름은 뭐야? (문서에 없는 질문)

검색된 원문과 파일명, 생성된 답변이 함께 출력됩니다. /exit로 종료합니다.

직접 준비한 UTF-8 .txt 또는 .md 문서 폴더도 지정할 수 있습니다.

```sh
uv run --package langgraph-langchain-rag python -m langgraph_langchain_rag.app ./my-docs
```

지정한 폴더의 바로 아래 파일만 읽습니다. 기본 모델은 gpt-4.1-mini이며
OPENAI_MODEL 환경 변수로 변경할 수 있습니다. 문서와 질문은 임베딩 API에,
검색된 문서와 질문은 생성 API에 전송되므로 민감한 문서는 사용하지 마세요.

## 코드 읽는 순서

1. rag.py의 build_index: Document -> TextSplitter -> Embeddings -> InMemoryVectorStore.
2. rag.py의 build_graph: retrieve -> generate 두 노드 및 State 정의.
3. app.py: 모델과 그래프를 생성하고 질문마다 invoke 호출.

```mermaid
flowchart LR
    START --> retrieve --> generate --> END
```

앱 시작 시 문서를 최대 300자 단위(50자 겹침)로 분할하고 임베딩을 저장합니다.
질문이 들어오면 Retriever가 유사한 문서 조각 최대 2개를 찾습니다.
프롬프트, 모델, 출력 파서를 LCEL의 파이프 연산자(|)로 연결합니다.
LangChain은 임베딩, 검색, 프롬프트, 모델 호출의 반복 코드를 처리하고,
LangGraph는 노드 실행과 상태 전달을 담당합니다.

기본 2-Step RAG는 질문마다 검색과 생성을 한 번씩 수행합니다.
유사도 검색은 관련 문서가 없어도 결과를 반환할 수 있습니다. 프롬프트로 근거 부족을
알리도록 요청하지만 환각을 완전히 방지하지는 않습니다. 유사도 임계값, 재검색,
리랭킹, 영구 저장, 대화 기록은 학습 범위를 줄이기 위해 제외했습니다.
메모리 인덱스는 앱 종료 시 사라지고 재실행 시 다시 생성됩니다. API 비용이 발생할 수 있습니다.

## 테스트

```sh
uv run --package langgraph-langchain-rag python -m unittest discover -s apps/langgraph-langchain-rag/tests
```

가짜 임베딩과 모델로 검색 순서, 상태 전달, 프롬프트와 빈 문서 오류를 확인합니다.
OpenAI API 키는 테스트에 필요하지 않습니다.
