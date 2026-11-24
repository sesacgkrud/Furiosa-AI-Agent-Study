# Day57 - (퓨리오사 NPU) RNGD LangChain Agent (create_agent · 메시지 흐름 · recursion_limit · 도구 오류 처리 · 계산 Agent 미니 프로젝트)

**학습 기간:** 2026-11-23

> Day54 에서는 `bind_tools` → `tool_calls` 확인 → `tool_map` 으로 도구를 직접 실행했지만, 오늘은 LangChain `create_agent` 로 Agent 를 만들어 "LLM 이 도구 선택 → 도구 실행 → 결과를 다시 LLM 에 전달 → 최종 답변" 반복을 Agent 가 알아서 하게 했다. RNGD furiosa-llm 서버(Qwen3-8B-FP8, `--enable-auto-tool-choice --tool-call-parser hermes`) 를 그대로 썼다.
>
> `result["messages"]` 를 하나씩 돌며 HumanMessage → AIMessage(tool_calls) → ToolMessage → AIMessage(최종 답변) 흐름을 확인하고 (f35_agent1 · 2), 사칙연산 도구 4 개 중 질문마다 알맞은 도구를 고르게 했다 (f36). 여러 단계 계산 질문에 `config={"recursion_limit": n}` 으로 Agent 반복 단계 수를 제한해 보고 (f37), 0 으로 나누기 질문을 try / except 로 감싸 오류가 나도 멈추지 않게 한 뒤 (f38), while 문 + input() 으로 계속 질문을 받는 계산 Agent 를 만들었다 (f39).

---

## 🎯 한눈에 보기

| 파일 | 내용 | 결과 |
|---|---|---|
| f35_agent1 | `create_agent` 첫 실습, 메시지 순번 · 타입 · 내용 출력 | "33과 7을 곱한 후 4를 더해줘" → 메시지 5 개, 최종 답 235 |
| f35_agent2 | AIMessage 의 `tool_calls` 이름 · 인자 출력 | multiply {'a': 33, 'b': 7} · add {'a': 231, 'b': 4} |
| f36_agent_tool | 도구 4 개(add · subtract · multiply · divide), 질문 4 개 for 문 | subtract 65 / multiply 96 / divide 25.0 / add 42 (질문마다 메시지 4 개) |
| f37_config | 3 단계 계산 + `recursion_limit` | subtract → multiply → add = 100 (메시지 6 개), limit 2 · 3 은 GraphRecursionError, 4 부터 정상 |
| f38_agent_error | "10을 0으로 나눠줘" + try / except | LLM 이 divide 를 부르지 않고 "0으로 나눌 수 없습니다" 직접 답변 |
| f39_agent_project | while + input() 계산 Agent (q 종료) | 질문을 계속 받고, 빈 입력은 건너뛰고, 오류는 출력 후 계속 |

---

## 📖 핵심 학습 내용

### 1. create_agent 로 Agent 만들기 (f35_agent1)

```python
from langchain.agents import create_agent

llm = get_llm(max_tokens=500)
agent = create_agent(
    model = llm,
    tools = [add, multiply],
    system_prompt = "계산이 필요하면 도구를 사용하세요. " # Agent에게 역할과 행동 지침을 부여한다.
)

result = agent.invoke({
    "messages" : [
        {"role" : "user", "content" : "33과 7을 곱한 후 4를 더해줘."}
    ]
})
```

- `bind_tools` · 도구 실행 · 결과 전달을 직접 하지 않아도 Agent 가 반복한다
- invoke 입력 · 출력 모두 `{"messages": [...]}` dict, 전체 대화가 `result["messages"]` 에 쌓여 돌아온다
- `result["messages"][-1].content` = 최종 답변 (`<think> ... </think>` 추론 과정이 같이 들어 있다)

```
1 HumanMessage  : 33과 7을 곱한 후 4를 더해줘.
2 AIMessage     : <think> 만 있고 tool_calls = multiply(33, 7) · add(231, 4)   (finish_reason 'tool_calls')
3 ToolMessage   : 231
4 ToolMessage   : 235
5 AIMessage     : 33과 7을 곱한 결과는 231입니다. 그 후 4를 더하면 최종 결과는 235입니다.   (finish_reason 'stop')
```

LLM 이 231 을 미리 계산해서 add 인자로 넣어 두 도구를 한 번에 요청했다. 마지막 AIMessage 의 `cached_tokens 467` 은 앞 대화가 Prefix Cache 로 재사용된 것이다.

### 2. tool_calls 확인 (f35_agent2)

```python
from langchain_core.messages import AIMessage

for i, msg in enumerate(result["messages"]):
    print(f"{i+1}번째 메세지")
    print("타입: ", type(msg).__name__)

    if isinstance(msg, AIMessage):
        for call in msg.tool_calls:
            print("도구 이름: ", call["name"])
            print("전달 인자: ", call["args"])
```

HumanMessage · ToolMessage 에는 tool_calls 가 없어서 `isinstance` 로 AIMessage 만 골랐다. 최종 답변 AIMessage 는 tool_calls 가 빈 리스트라 출력이 없다.

### 3. 도구 4 개 · 질문 4 개 (f36_agent_tool)

```python
tools = [add, subtract, multiply, divide]

questions = [
    "100에서 35를 빼줘. ",
    "12와 8을 곱해줘. ",
    "100을 4로 나눠줘. ",
    "15와 27을 더해줘. "
]

for question in questions:
    result = agent.invoke({"messages" : [{"role" : "user", "content" : question}]})
```

| 질문 | 도구 | 전달 인자 | 결과 |
|---|---|---|---|
| 100에서 35를 빼줘 | subtract | {'a': 100, 'b': 35} | 65 |
| 12와 8을 곱해줘 | multiply | {'a': 12, 'b': 8} | 96 |
| 100을 4로 나눠줘 | divide | {'a': 100, 'b': 4} | 25.0 |
| 15와 27을 더해줘 | add | {'a': 15, 'b': 27} | 42 |

- 리스트 원소 사이에는 쉼표가 있어야 질문 4 개가 된다 (쉼표 없이 나란히 쓴 문자열은 하나로 이어 붙는다 → f37 의 question 이 이 방식)
- `divide` 는 `/` 라 결과가 float (25.0)
- 질문마다 invoke 를 따로 하므로 매번 새 대화다

### 4. 여러 단계 계산 + recursion_limit (f37_config)

```python
question = (
    "65에서 35를 뺀 후 "
    "그 결과에 3을 곱하고 "
    "마지막으로 10을 더해줘 "
)

result = agent.invoke(
    {"messages" : [{"role" : "user", "content" : question}]},
    config={"recursion_limit" : 20}
)
```

- subtract(65, 35) → multiply(30, 3) → add(90, 10) = **100**, 세 도구를 AIMessage 하나에서 한 번에 불러 메시지 6 개
- `recursion_limit` : Agent(그래프) 반복 단계 수 제한. 2 · 3 은 `GraphRecursionError: Recursion limit of 3 reached without hitting a stop condition.`, 4 부터 정상
- LLM 이 도구를 하나씩 나눠 부르면 단계가 늘어나 더 큰 값이 필요하다

### 5. 도구 오류 처리 (f38_agent_error)

```python
system_prompt = (
    "계산이 필요하면 도구를 사용하세요. "
    "도구 실행에 실패하면 오류를 설명하세요. "
)

try:
    result = agent.invoke({"messages" : [{"role" : "user", "content" : "10을 0으로 나눠줘"}]})
    ...
except ValueError as e:
    print("계산 오류: ", e)
except Exception as e:
    print("실행 오류: ", type(e).__name__, e)
```

- 실행 결과 LLM 이 divide 를 부르지 않고 "10을 0으로 나눌 수 없습니다" 라고 직접 답했다 (메시지 2 개)
- divide(10, 0) 을 부르면 `ZeroDivisionError` 가 Agent 밖으로 그대로 나온다 (Agent 는 인자 타입 · 개수 오류만 ToolMessage 로 바꿔 LLM 에 돌려준다)
- `ZeroDivisionError` 는 ValueError 의 자식이 아니라 `except Exception` 에서 잡힌다

### 6. 계산 Agent 미니 프로젝트 (f39_agent_project)

```python
def run_agent(question):
    result = agent.invoke({"messages" : [{"role" : "user", "content" : question}]},
                          config={"recursion_limit" : 20})
    ...   # 도구 이름 · 전달 인자 · 최종 답변 출력
    return result

while True:
    question = input("\n계산할 질문을 입력하세요. (종료: q) : ")

    if question.lower() == "q":
        print("Agent 종료")
        break

    if not question.strip():
        continue

    try:
        run_agent(question)
    except Exception as e:
        print("오류 발생: ", type(e).__name__, e)
```

- system_prompt 에 역할("계산 전문 Agent") · 단계 순서 · 오류 설명 지침을 함께 넣었다
- `q` (대소문자 무관) 는 종료, Enter 만 누르면 건너뛰고, 오류가 나도 다음 질문을 받는다
- 질문마다 새 invoke 라 앞 질문 결과는 기억하지 않는다

---

## 📂 학습 파일

- `furiosa02_rngd/f35_agent1.py` - create_agent 첫 실습, 메시지 흐름 출력
- `furiosa02_rngd/f35_agent2.py` - AIMessage tool_calls 이름 · 인자 출력
- `furiosa02_rngd/f36_agent_tool.py` - 사칙연산 도구 4 개 · 질문 4 개
- `furiosa02_rngd/f37_config.py` - 여러 단계 계산 · recursion_limit
- `furiosa02_rngd/f38_agent_error.py` - 0 으로 나누기 · try / except
- `furiosa02_rngd/f39_agent_project.py` - while + input() 계산 Agent

---

## ✅ 성과

- `create_agent` 로 도구 선택 · 실행 · 결과 전달 반복을 Agent 에 맡겼다
- `result["messages"]` 로 HumanMessage → AIMessage(tool_calls) → ToolMessage → AIMessage 흐름을 확인했다
- 질문에 따라 사칙연산 도구 4 개 중 알맞은 도구를 고르는 것을 확인했다
- `recursion_limit` 으로 Agent 반복 단계를 제한하고 GraphRecursionError 를 확인했다
- 도구 오류를 try / except 로 잡고, while + input() 으로 계속 질문을 받는 계산 Agent 를 만들었다

---

## 🧠 핵심 개념

```
create_agent(model, tools, system_prompt)
  → agent.invoke({"messages": [{"role": "user", "content": 질문}]}, config={"recursion_limit": n})

  model 노드 : LLM 이 tool_calls 를 만들면 → tools 노드 : 도구 실행 → ToolMessage → 다시 model 노드
             tool_calls 가 없으면 → 종료 (마지막 AIMessage = 최종 답변)

  result["messages"]
    HumanMessage   질문
    AIMessage      tool_calls [{'name', 'args', 'id', 'type'}]
    ToolMessage    도구 실행 결과 (tool_call_id 로 요청과 연결)
    AIMessage      최종 답변 (tool_calls = [])

  recursion_limit 너무 작음 → GraphRecursionError
  도구 안에서 예외 (ZeroDivisionError) → Agent 밖으로 그대로 → try / except Exception
```

---

## 💡 주요 학습 포인트

1. **create_agent**: model · tools · system_prompt 로 Agent 생성, 도구 호출 반복을 Agent 가 처리
2. **system_prompt**: Agent 에게 역할과 행동 지침을 준다 (도구 사용 · 단계 순서 · 오류 설명)
3. **messages**: invoke 입력 · 출력 모두 `{"messages": [...]}`, `[-1]` 이 최종 답변
4. **ToolMessage**: Agent 가 실행한 도구 결과, `tool_call_id` 로 tool_calls 와 연결
5. **tool_calls 한 번에 여러 개**: LLM 이 중간 결과를 미리 계산해 여러 도구를 한 번에 요청하기도 한다
6. **recursion_limit**: Agent 반복 단계 수 제한, 부족하면 GraphRecursionError
7. **도구 오류**: ZeroDivisionError 는 Agent 밖으로 나온다 → try / except Exception
8. **while True + input()**: q 로 종료, 빈 입력은 continue, 질문마다 새 대화

---

[⬅️ Day56](Day56.md) · [🏠 전체 목차](../README.md) · [Day58 ➡️](Day58.md)
