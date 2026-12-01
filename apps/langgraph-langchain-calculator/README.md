# langgraph-langchain-calculator

기존 [langgraph-calculator](../langgraph-calculator/README.md)와 같은 기능을 LangGraph 구조는 그대로 유지하고 LangChain의 구성 요소만 활용한 독립적인 학습 예제입니다. 기존 앱에는 의존하지 않으며 안전한 계산기와 터미널 입력 코드는 동일하게 유지해 비교할 수 있습니다.

## 실행

저장소 루트에서 Python 3.12와 uv를 사용합니다. OpenAI API 키가 필요하며 사용량에 따라 비용이 발생합니다.

```sh
uv sync --package langgraph-langchain-calculator
export OPENAI_API_KEY="본인의 API 키"
uv run --package langgraph-langchain-calculator python -m langgraph_langchain_calculator.app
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

기존 앱처럼 그래프를 직접 정의합니다. 고수준 에이전트 팩토리인 `create_agent()`는 사용하지 않습니다.

```python
model_with_tools = model.bind_tools([calculate])

def call_model(state: MessagesState):
    response = model_with_tools.invoke(state["messages"])
    return {"messages": [response]}

def next_node(state: MessagesState):
    return "tools" if state["messages"][-1].tool_calls else END

graph = StateGraph(MessagesState)
graph.add_node("model", call_model)
graph.add_node("tools", ToolNode([calculate], handle_tool_errors=True))
graph.add_edge(START, "model")
graph.add_conditional_edges("model", next_node, {"tools": "tools", END: END})
graph.add_edge("tools", "model")
return graph.compile()
```

```mermaid
flowchart TD
    A[START] --> B[model: ChatOpenAI]
    B -->|도구 호출 있음| C[tools: ToolNode]
    C --> B
    B -->|도구 호출 없음| D[END]
```

## 기존 LangGraph 예제와 비교

| 개념 | 기존 langgraph-calculator | 새로운 langgraph-langchain-calculator |
| --- | --- | --- |
| LLM 호출 | OpenAI SDK 직접 호출 및 응답 변환 | ChatOpenAI.invoke |
| 도구 스키마 | JSON Schema 직접 작성 | LangChain의 @tool, bind_tools |
| 상태 | TypedDict 및 전체 메시지 목록 반환 | LangGraph의 MessagesState와 메시지 reducer |
| 도구 실행 | JSON 파싱, 함수 실행, 결과 메시지와 ID 직접 연결 | LangGraph의 ToolNode |
| 노드, 간선, 조건 분기 | StateGraph로 직접 정의 | 동일하게 직접 정의 |
| 실행 | graph.invoke | 동일 |

`MessagesState`와 `ToolNode`는 LangGraph가 제공하는 편의 기능이며, `ChatOpenAI`와 `@tool`은 LangChain 구성 요소입니다. 전체 `langchain` 패키지나 `create_agent` 없이 필요한 패키지만 사용합니다.

먼저 기존 앱의 `agent.py`를 읽고 이 앱의 `agent.py`와 비교하세요. 그래프 구조와 질문 처리 방식은 같고, LLM API 및 도구 실행에 필요한 반복 코드만 줄어듭니다. MessagesState는 노드가 반환한 새 메시지를 기존 상태에 병합합니다.

## 파일 구성

- `app.py`: ChatOpenAI 생성과 터미널 실행.
- `agent.py`: 도구, 상태, 모델/도구 노드, 조건 분기, 그래프 실행. 기존 앱과 같은 구조.
- `calculator.py`: 기존과 동일한 안전한 AST/Decimal 기반 사칙연산.
- `cli.py`: 기존과 동일한 터미널 입력과 출력.

## 테스트

실제 OpenAI API를 호출하지 않고 가짜 모델로 도구 반복, 다중 도구 호출, 계산 오류, 독립 질문 및 터미널 동작을 검증합니다.

```sh
uv run --package langgraph-langchain-calculator python -m unittest discover -s apps/langgraph-langchain-calculator/tests
```

워크스페이스 의존성이 바뀌었으므로 lockfile 갱신이 필요하면 루트에서 `uv lock`을 실행합니다.
