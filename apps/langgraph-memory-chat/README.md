# LangGraph Memory Chat

LangGraph의 상태, 메시지 리듀서, Checkpointer, Thread ID를 학습하는 터미널 앱입니다.
기존 독립 질문 앱과 달리 SQLite에 대화를 저장하여 앱을 재실행해도 이어서 대화할 수 있습니다.

## 실행

저장소 루트에서 Python 3.12, uv, OpenAI API 키를 사용합니다.

```sh
uv sync --package langgraph-memory-chat
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-memory-chat python -m langgraph_memory_chat.app
```

1. `내 이름은 기원이야.`라고 입력합니다.
2. `내 이름이 뭐였지?`라고 질문합니다.
3. `/exit`로 종료한 다음 같은 명령으로 앱을 다시 실행합니다.
4. `내가 알려준 이름은 뭐야?`라고 질문하면 저장된 대화가 모델에 전달됩니다.

`/history`는 저장된 메시지를 조회하고, `/exit`는 종료합니다.
기본 모델은 gpt-4.1-mini이며 OPENAI_MODEL 환경 변수로 변경할 수 있습니다.

## 대화 분리

```sh
uv run --package langgraph-memory-chat python -m langgraph_memory_chat.app --thread-id study
uv run --package langgraph-memory-chat python -m langgraph_memory_chat.app --thread-id work
```

같은 DB 파일 안에서도 thread_id가 다르면 서로 다른 대화 상태를 사용합니다.
기본 thread_id는 `default`, 기본 파일은 실행 위치 기준 `.memory-chat/chat.sqlite3`입니다.
`--db-path ./other.sqlite3`로 변경할 수 있습니다.

## 코드 읽는 순서

1. chat.py: MessagesState와 답변 생성 노드, 그래프, Checkpointer 연결.
2. app.py: SQLite 연결, thread_id 설정, 사용자 입력 및 상태 조회.
3. tests/test_chat.py: 누적 메시지, 연결 재생성 및 대화 분리 검증.

```mermaid
flowchart LR
    START --> generate --> END
    DB[(SQLite 체크포인트)] -. 상태 복원 .-> START
    END -. 상태 저장 .-> DB
```

- **MessagesState**: 메시지 목록과 add_messages 리듀서를 내장한 상태 타입입니다.
- **add_messages**: ID를 기준으로 메시지를 추가하거나 갱신합니다. 노드에서는 전체 기록이 아니라 새 AIMessage만 반환합니다.
- **Checkpointer**: 그래프 실행 단계의 상태를 저장하고 다음 실행 시 복원합니다.
- **Thread ID**: 동일한 대화의 체크포인트를 찾는 키입니다.
- **LangChain**: HumanMessage, AIMessage, SystemMessage 및 ChatOpenAI 모델 호출을 처리합니다.

사용자 입력은 이번 질문만 전달합니다. LangGraph가 이전 상태를 복원하고 메시지를 병합하며,
답변 생성 노드가 시스템 지침과 누적 대화를 모델에 전달합니다. 별도의 SQL 작성이나 직접적인 목록 누적은 하지 않습니다.
체크포인트는 최종 답변뿐 아니라 실행 중간에도 저장될 수 있습니다.

## 학습 범위와 주의사항

- SQLite 파일은 로컬에 저장되지만 모델 호출 시 누적 대화가 OpenAI API로 전달됩니다. 민감한 정보를 입력하지 마세요.
- 기본 DB 폴더는 Git에서 제외됩니다. 다른 경로를 사용하면 직접 관리해야 합니다.
- 대화가 길어지면 입력 토큰 비용이 늘어날 수 있고 모델의 컨텍스트 한도를 초과할 수 있습니다.
- 메시지 요약/압축, 장기 사용자 프로필 메모리, 자동 재시도 및 다중 프로세스 동시 사용은 이번 예제 범위에서 제외합니다.
- 전체 대화 기록을 지우려면 앱을 종료한 후 DB 파일을 직접 삭제하세요.

## 테스트

```sh
uv run --package langgraph-memory-chat python -m unittest discover -s apps/langgraph-memory-chat/tests
```

가짜 모델과 임시 SQLite DB를 사용하며 API 키가 필요하지 않습니다.
