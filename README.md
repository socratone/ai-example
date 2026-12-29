# ai-example

uv 워크스페이스 기반 모노레포입니다. `modal-chat`은 Modal GPU의 Qwen 모델과 대화하는 터미널 앱입니다. `langgraph-calculator`는 OpenAI SDK와 LangGraph로 사칙연산 도구를 호출하는 별도 터미널 앱입니다. `langgraph-langchain-calculator`는 같은 계산기 기능을 LangGraph의 그래프 구조를 유지하고 LangChain 구성 요소로 반복 코드를 줄인 학습용 앱입니다. 위 세 모델 앱은 질문마다 독립적으로 처리하며 대화 기록은 저장하지 않습니다. `langgraph-memory-chat`은 SQLite 체크포인터를 사용하여 대화 상태를 저장하는 앱입니다. `exam-pdf-splitter`는 시험지 PDF를 문항별 PNG로 저장하는 로컬 앱입니다.

## 준비

Python 3.12와 uv가 필요합니다. Modal 계정과 GPU 결제 수단은 modal-chat을 실행할 때만 필요합니다.

```sh
uv sync --package modal-chat
uv run --package modal-chat modal setup
```

`modal setup`은 처음 한 번만 실행하면 됩니다.

## 실행

```sh
uv run --package modal-chat modal run -q -m modal_chat.app
```

계산 도구 앱은 다음 명령으로 실행합니다. 자세한 설명은 [langgraph-calculator README](apps/langgraph-calculator/README.md)를 참고하세요.

```sh
uv sync --package langgraph-calculator
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-calculator python -m langgraph_calculator.app
```

LangGraph + LangChain 계산기 예제는 아래 명령으로 실행합니다. [langgraph-langchain-calculator README](apps/langgraph-langchain-calculator/README.md)에서 기존 LangGraph 예제와의 차이를 확인할 수 있습니다.

```sh
uv sync --package langgraph-langchain-calculator
uv run --package langgraph-langchain-calculator python -m langgraph_langchain_calculator.app
```

`modal-chat`의 `-q`는 Modal의 진행 표시가 터미널 입력 프롬프트와 겹치지 않도록 합니다. `질문> ` 프롬프트에 메시지를 입력합니다. `/exit`으로 종료할 수 있습니다. modal-chat의 첫 실행에서는 원격 이미지 생성과 모델 다운로드 때문에 시간이 걸릴 수 있습니다. 모델 파일은 Modal Volume에 캐시됩니다. 응답은 생성 완료 후 한 번에 표시됩니다.

## LangGraph + LangChain RAG

텍스트 문서를 분할·임베딩한 후 유사 문서를 검색해 답변하는 학습 앱입니다.

```sh
uv sync --package langgraph-langchain-rag
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-langchain-rag python -m langgraph_langchain_rag.app
```

자세한 설명은 [RAG README](apps/langgraph-langchain-rag/README.md)를 참고하세요.

## LangGraph + LangChain + ChromaDB RAG

기존 RAG와 같은 구조에서 벡터 저장소를 로컬 ChromaDB로 변경한 학습 앱입니다.

```sh
uv sync --package langgraph-langchain-chroma-rag
uv run --package langgraph-langchain-chroma-rag python -m langgraph_langchain_chroma_rag.app
```

자세한 설명은 [ChromaDB RAG README](apps/langgraph-langchain-chroma-rag/README.md)를 참고하세요.

## LangGraph Memory Chat

같은 thread_id의 대화를 SQLite에 저장하고 앱 재실행 시 복원하는 학습 앱입니다.

```sh
uv sync --package langgraph-memory-chat
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-memory-chat python -m langgraph_memory_chat.app
```

`--thread-id study`로 별도 대화를 선택하고 `/history`로 기록을 확인할 수 있습니다.
자세한 설명은 [Memory Chat README](apps/langgraph-memory-chat/README.md)를 참고하세요.

## 시험지 PDF 분할

```sh
uv run --package exam-pdf-splitter exam-pdf-splitter ./exam.pdf
```

분할 옵션과 스캔본 사용법은 [exam-pdf-splitter README](apps/exam-pdf-splitter/README.md)를 참고하세요.

## 테스트

```sh
uv run --package modal-chat python -m unittest discover -s apps/modal-chat/tests
uv run --package langgraph-calculator python -m unittest discover -s apps/langgraph-calculator/tests
uv run --package langgraph-langchain-calculator python -m unittest discover -s apps/langgraph-langchain-calculator/tests
uv run --package langgraph-langchain-rag python -m unittest discover -s apps/langgraph-langchain-rag/tests
uv run --package langgraph-langchain-chroma-rag python -m unittest discover -s apps/langgraph-langchain-chroma-rag/tests
uv run --package langgraph-memory-chat python -m unittest discover -s apps/langgraph-memory-chat/tests
uv run --package exam-pdf-splitter python -m unittest discover -s apps/exam-pdf-splitter/tests
```

이 테스트는 Modal 및 OpenAI API 호출 없이 동작을 확인합니다.
