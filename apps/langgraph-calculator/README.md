# langgraph-calculator

OpenAI Python SDK와 LangGraph의 기본 원리를 이해하기 위한 터미널 계산기 예제입니다.
Modal이나 GPU, vLLM, LangChain의 모델 래퍼는 사용하지 않습니다.

## 실행

저장소 루트에서 Python 3.12와 uv를 사용합니다. OpenAI API 키가 필요하고 API 사용량에 따라 비용이 발생합니다.

```sh
uv sync --package langgraph-calculator
export OPENAI_API_KEY="본인의 API 키"
# 선택: 기본 모델은 gpt-4.1-mini
# export OPENAI_MODEL="gpt-4.1-mini"
uv run --package langgraph-calculator python -m langgraph_calculator.app
```

API 키는 저장소에 커밋하지 않습니다. 의존성 변경 후 uv.lock 갱신이 필요하면 저장소 루트에서 `uv lock`을 실행합니다.

```text
질문> 12.5 * (8 - 3)을 계산해 줘
AI> 62.5입니다.
질문> /exit
```

## 그래프

```mermaid
flowchart TD
    A[START] --> B[model: OpenAI SDK 호출]
    B -->|도구 호출 있음| C[tools: Python 계산]
    C --> B
    B -->|도구 호출 없음| D[END]
```

1. 질문과 도구 설명서(TOOLS)를 OpenAI에 전송합니다.
2. 모델이 도구 호출을 요청하면 JSON 인자를 읽고 Python 계산 함수를 실행합니다.
3. 계산 결과를 tool_call_id와 함께 메시지에 추가합니다.
4. 모델을 다시 호출해 결과를 전달하고 최종 답변을 받습니다.
5. 추가 도구 호출이 없으면 그래프가 종료됩니다. 각 질문은 독립적입니다.

## 코드 읽는 순서

- `app.py`: OpenAI 클라이언트를 생성하고 터미널과 그래프를 연결합니다.
- `agent.py`: State, 모델 노드, 도구 노드, 조건 분기와 그래프 실행을 정의합니다. 이 파일이 핵심입니다.
- `calculator.py`: 안전한 수식 계산을 담당합니다. 입력 문자열을 Python 코드로 실행하지 않습니다.
- `cli.py`: 질문을 반복 입력받고 결과를 출력합니다.

`State`는 노드들이 공유하는 메시지 목록이고, 노드는 그 목록에 새 메시지를 추가한 결과를 반환합니다. Edge는 다음 노드를 결정합니다. OpenAI SDK의 Chat Completions API를 직접 사용해 tool_calls와 tool_call_id를 눈으로 확인할 수 있습니다.

## 테스트

실제 API 호출 없이 가짜 모델 응답으로 일반 답변, 도구 실행, 반복 호출, 오류 및 터미널 동작을 확인할 수 있습니다.

```sh
uv run --package langgraph-calculator python -m unittest discover -s apps/langgraph-calculator/tests
```
