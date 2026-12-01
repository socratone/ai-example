# langchain-calculator

기존 [langgraph-calculator](../langgraph-calculator/README.md)와 같은 기능을 LangChain 1.x의 `create_agent`로 구현한 독립적인 학습 예제입니다. 기존 앱에는 의존하지 않으며 안전한 계산기와 터미널 입력 코드는 동일하게 유지해 비교할 수 있습니다.

## 실행

저장소 루트에서 Python 3.12와 uv를 사용합니다. OpenAI API 키가 필요하며 사용량에 따라 비용이 발생합니다.

```sh
uv sync --package langchain-calculator
export OPENAI_API_KEY="본인의 API 키"
uv run --package langchain-calculator python -m langchain_calculator.app
```

기본 모델은 기존 예제와 같은 `gpt-4.1-mini`입니다. 필요하면 `OPENAI_MODEL` 환경 변수로 변경합니다. API 키를 커밋하지 않습니다. Modal, GPU, vLLM은 필요하지 않습니다.

```text
질문> 12.5 * (8 - 3)을 계산해 줘
AI> 62.5입니다.
질문> 안녕
AI> 안녕하세요!
질문> /exit
```

응답 표현은 실행마다 달라질 수 있습니다. 질문마다 독립적으로 실행합니다.

## 핵심 코드

```python
@tool
def calculate(expression: str) -> str:
    """괄호와 소수를 포함한 사칙연산 수식을 계산합니다."""
    try:
        return evaluate(expression)
    except ValueError as exc:
        return f"계산 오류: {exc}"

agent = create_agent(model=model, tools=[calculate], system_prompt="...")
result = agent.invoke({"messages": [{"role": "user", "content": question}]})
```

`@tool`이 함수의 이름, 타입 힌트, docstring을 읽어 모델에 전달할 도구 스키마를 생성합니다. `create_agent`는 내부적으로 LangGraph를 이용해 모델과 도구 사이의 반복 실행을 구성합니다. 모델은 실행할 도구를 선택하고, 실제 계산은 Python 함수가 수행합니다.

```mermaid
flowchart TD
    A[사용자 질문] --> B[모델 호출]
    B -->|도구 요청 있음| C[계산 함수 실행]
    C --> B
    B -->|도구 요청 없음| D[최종 답변]
```

## LangGraph 예제와 비교

| 개념 | 기존 LangGraph | 새로운 LangChain |
| --- | --- | --- |
| 모델 호출 | OpenAI SDK 직접 호출 | ChatOpenAI |
| 도구 설명 | JSON Schema 직접 작성 | @tool |
| 상태 | TypedDict 및 메시지 추가 | 내장 메시지 상태 |
| 노드/간선 | StateGraph에서 직접 정의 | create_agent 내부에서 구성 |
| 도구 호출/결과 | JSON 파싱 및 ID 연결 직접 처리 | 자동 실행 및 ToolMessage 생성 |
| 실행 | graph.invoke | agent.invoke |

먼저 기존 예제의 `agent.py`에서 직접 작성한 흐름을 읽고, 이 예제의 `app.py`에서 같은 역할을 하는 추상화를 확인해 보세요. 내부적으로 LangGraph를 사용하기 때문에 실행 방식 자체가 달라지는 것이 아니라, 직접 구현해야 할 코드가 줄어듭니다.

## 파일 구성

- `app.py`: 도구 정의, 에이전트 생성, 실행. 핵심 학습 코드입니다.
- `calculator.py`: 기존 예제와 같은 AST/Decimal 기반 수식 계산. eval을 사용하지 않습니다.
- `cli.py`: 터미널 입력과 출력, 종료 및 오류 처리.

## 테스트

실제 OpenAI API를 호출하지 않고 가짜 채팅 모델을 통해 LangChain의 도구 반복 실행, 다중 호출, 오류 처리 및 독립적인 질문을 테스트합니다.

```sh
uv run --package langchain-calculator python -m unittest discover -s apps/langchain-calculator/tests
```

워크스페이스 의존성이 바뀌었으므로 lockfile 갱신이 필요하면 루트에서 `uv lock`을 실행합니다.

참고: [LangChain Agents](https://docs.langchain.com/oss/python/langchain/agents), [ChatOpenAI](https://docs.langchain.com/oss/python/integrations/chat/openai)
