# f36_agent_tool.py 베이스

# [목적] 한 질문 안에 빼기 → 곱하기 → 더하기 3 단계 계산을 넣어, Agent 가 도구를 여러 번 이어서 부르는지 확인
#        config={"recursion_limit" : n} 으로 Agent 반복 횟수(그래프 단계 수) 를 제한해 볼 수 있다
# [흐름] @tool 4 개 → create_agent → agent.invoke(질문 1 개, config) → 메시지 흐름 출력 → 최종 답변 출력

from kingkeras import get_llm
from langchain_core.tools import tool
from langchain.agents import create_agent
from langchain_core.messages import AIMessage

#1. 도구 정의 (@tool : 함수 이름 → 도구 이름, docstring → 도구 설명, Type Hint → 매개변수 타입)
@tool
def add(a:int, b:int) -> int:
    """ 두 정수를 더합니다. """
    return a + b

@tool
def subtract(a:int, b:int) -> int:
    """ 첫 번째 정수에서 두 번째 정수를 뺍니다. """
    return a - b

@tool
def multiply(a:int, b:int) -> int: # Type Hint
    """ 두 정수를 곱합니다. """
    return a * b

@tool
def divide(a:int, b:int) -> float:
    """ 첫 번째 정수를 두 번째 정수로 나눕니다. """
    return a / b

#2. 모델 · 도구 리스트
llm = get_llm(max_tokens=500)   # <think> 포함 응답 1 번에 약 100~130 토큰이라 500 이면 충분
tools = [add, subtract, multiply, divide]

#3. Agent 생성 (도구 호출 → 실행 → 결과를 다시 LLM 에 넘기는 반복을 Agent 가 알아서 한다)
agent = create_agent(
    model = llm,
    tools = tools,
    system_prompt = "계산이 필요하면 도구를 사용하세요. " # Agent에게 역할과 행동 지침을 부여한다.
)

#4. 질문 1 개 (65 - 35 = 30 → 30 × 3 = 90 → 90 + 10 = 100, subtract → multiply → add 순서로 불러야 한다)
question = (
    "65에서 35를 뺀 후 "
    "그 결과에 3을 곱하고 "
    "마지막으로 10을 더해줘 "
)

result = agent.invoke(
    {
    "messages" : [
        {"role" : "user", "content" : question}
        ]
    },
    config={"recursion_limit" : 20}    # Agent 반복 단계 수 제한 (너무 작으면 GraphRecursionError)
                                       # 실행해 보니 2 · 3 은 에러, 4 부터 정상 (도구 3 개를 한 번에 불렀을 때 기준,
                                       # LLM 이 도구를 하나씩 나눠 부르면 단계가 늘어나 더 큰 값이 필요하다)
                                       # 에러 메시지 : GraphRecursionError: Recursion limit of 3 reached without hitting a stop condition.
)

# 메시지 흐름 : 1 HumanMessage(질문) → 2 AIMessage(tool_calls 3 개) → 3 ~ 5 ToolMessage(도구 실행 결과 3 개) → 6 AIMessage(최종 답변)
# ※ LLM 이 30 · 90 을 미리 계산해서 multiply · add 인자로 넣어 세 도구를 한 번에 불렀다 (도구 결과를 기다려 하나씩 부르면 메시지가 더 많아진다)
for i, msg in enumerate(result["messages"]):
    print(f"{i+1}번째 메세지")
    print("타입: ", type(msg).__name__)
    # print("내용: ", msg.content)

    if isinstance(msg, AIMessage):
        for call in msg.tool_calls:
            print("도구 이름: ", call["name"])
            print("전달 인자: ", call["args"])

    print("==================================================")

# for 문 밖 : 최종 답변 한 번만 출력 (content 에 <think> ... </think> 추론 과정이 같이 들어 있다)
print("최종 답변: ", result["messages"][-1].content)

# 1번째 메세지
# 타입:  HumanMessage
# ==================================================
# 2번째 메세지
# 타입:  AIMessage
# 도구 이름:  subtract
# 전달 인자:  {'a': 65, 'b': 35}
# 도구 이름:  multiply
# 전달 인자:  {'a': 30, 'b': 3}
# 도구 이름:  add
# 전달 인자:  {'a': 90, 'b': 10}
# ==================================================
# 3번째 메세지
# 타입:  ToolMessage
# ==================================================
# 4번째 메세지
# 타입:  ToolMessage
# ==================================================
# 5번째 메세지
# 타입:  ToolMessage
# ==================================================
# 6번째 메세지
# 타입:  AIMessage
# ==================================================
# 최종 답변:  <think>
# Okay, let me see. The user asked to subtract 35 from 65 first. So I called the subtract function with 65 and 35, which gave 30. Then they wanted to multiply that result by 3, so I used the multiply function with 30 and 3, resulting in 90. Finally, adding 10 to that, I used the add function with 90 and 10, which gives 100. All the steps check out. The final answer should be 100. I'll make sure to present that clearly.
# </think>

# 65에서 35를 뺀 후 그 결과에 3을 곱하고, 마지막으로 10을 더한 최종 결과는 **100**입니다.