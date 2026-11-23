# f35_agent2.py 베이스

# [목적] create_agent 에 사칙연산 도구 4 개(add · subtract · multiply · divide) 를 주고, 질문 4 개를 차례로 보내
#        Agent 가 질문마다 알맞은 도구를 골라 실행하는지 메시지 흐름(HumanMessage → AIMessage → ToolMessage → AIMessage) 으로 확인
# [흐름] @tool 4 개 → tools 리스트 → create_agent(model, tools, system_prompt)
#        → 질문 for 문 : agent.invoke → result["messages"] 를 하나씩 돌며 타입 · 도구 이름 · 전달 인자 출력
#        → 메시지를 다 본 뒤 마지막 메시지(최종 답변) 출력
# ※ LLM 은 실행할 때마다 결과가 조금씩 다르다. 가끔 같은 도구를 두 번 부르기도 한다 (예: multiply {'a': 12, 'b': 8} 두 번 → 메시지 6 개)
#   코드 오류는 아니다. 도구를 한 번만 부르면 메시지는 4 개다
# ※ 질문마다 agent.invoke 를 따로 하므로 매번 새 대화다 (앞 질문의 메시지는 다음 질문에 이어지지 않는다)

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
    return a / b    # / 는 결과가 float → 100 / 4 = 25.0 (b 가 0 이면 ZeroDivisionError)

#2. 모델 · 도구 리스트
llm = get_llm(max_tokens=500)   # <think> 포함 응답 1 번에 약 100~130 토큰이라 500 이면 충분
tools = [add, subtract, multiply, divide]

#3. Agent 생성 (도구 호출 → 실행 → 결과를 다시 LLM 에 넘기는 반복을 Agent 가 알아서 한다)
agent = create_agent(
    model = llm,
    tools = tools,
    system_prompt = "계산이 필요하면 도구를 사용하세요. " # Agent에게 역할과 행동 지침을 부여한다.
)

#4. 질문 4 개 (빼기 · 곱하기 · 나누기 · 더하기 → 각각 subtract · multiply · divide · add 를 골라야 한다)
questions = [
    "100에서 35를 빼줘. ",     # 리스트 원소 사이 쉼표 필수 (쉼표가 없으면 문자열이 이어 붙어 질문 1 개가 된다)
    "12와 8을 곱해줘. ",
    "100을 4로 나눠줘. ",
    "15와 27을 더해줘. "
]

for question in questions:
    print("\n질문: ", question)

    result = agent.invoke({
        "messages" : [
            {"role" : "user", "content" : question}
        ]
    })

    # 메시지 흐름 : 1 HumanMessage(질문) → 2 AIMessage(tool_calls) → 3 ToolMessage(도구 실행 결과) → 4 AIMessage(최종 답변)
    for i, msg in enumerate(result["messages"]):
        print(f"{i+1}번째 메세지")
        print("타입: ", type(msg).__name__)
        # print("내용: ", msg.content)

        # AIMessage 만 tool_calls 가 있다 (최종 답변 AIMessage 는 tool_calls 가 빈 리스트라 출력 없음)
        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                print("도구 이름: ", call["name"])
                print("전달 인자: ", call["args"])

        print("==================================================")

    # 안쪽 for 문 밖 : 질문 하나에 최종 답변 한 번만 출력 (content 에 <think> ... </think> 추론 과정이 같이 들어 있다)
    print("최종 답변: ", result["messages"][-1].content)

    # 질문:  100에서 35를 빼줘. 
    # 1번째 메세지
    # 타입:  HumanMessage
    # ==================================================
    # 2번째 메세지
    # 타입:  AIMessage
    # 도구 이름:  subtract
    # 전달 인자:  {'a': 100, 'b': 35}
    # ==================================================
    # 3번째 메세지
    # 타입:  ToolMessage
    # ==================================================
    # 4번째 메세지
    # 타입:  AIMessage
    # ==================================================
    # 최종 답변:  <think>
    # Okay, let me see. The user asked to subtract 35 from 100, so I called the subtract function with a=100 and b=35. The tool response came back with 65. ...
    # </think>
    # 100 - 35 = 65
    # 답변: 65

    # 질문:  12와 8을 곱해줘. 
    # (메시지 4 개, 2번째 AIMessage) 도구 이름:  multiply / 전달 인자:  {'a': 12, 'b': 8}
    # 최종 답변:  <think> ... </think>
    # 12과 8을 곱한 결과는 96입니다.

    # 질문:  100을 4로 나눠줘. 
    # (메시지 4 개, 2번째 AIMessage) 도구 이름:  divide / 전달 인자:  {'a': 100, 'b': 4}
    # 최종 답변:  <think> ... </think>
    # 100 ÷ 4 = 25.0
    # 결과는 25입니다.

    # 질문:  15와 27을 더해줘. 
    # (메시지 4 개, 2번째 AIMessage) 도구 이름:  add / 전달 인자:  {'a': 15, 'b': 27}
    # 최종 답변:  <think> ... </think>
    # 15과 27을 더한 결과는 42입니다.
