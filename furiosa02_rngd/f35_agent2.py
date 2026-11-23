# f35_agent1.py 베이스

# [목적] f35_agent1 과 같은 Agent · 질문에서 msg.content 대신 AIMessage 의 tool_calls 를 꺼내,
#        Agent 가 어떤 도구를 어떤 인자로 불렀는지 확인
# [흐름] @tool 2 개 → create_agent → agent.invoke → result["messages"] for 문 : 순번 · 타입 출력
#        → isinstance(msg, AIMessage) 이면 tool_calls 의 name · args 출력
# [결과] 2 번째 AIMessage 하나에 multiply {'a': 33, 'b': 7} · add {'a': 231, 'b': 4} 두 호출이 같이 들어 있다
#        → ToolMessage 2 개 → 마지막 AIMessage 는 tool_calls 가 빈 리스트라 도구 출력 없음

from kingkeras import get_llm
from langchain_core.tools import tool
from langchain.agents import create_agent

@tool
def add(a:int, b:int) -> int:
    """ 두 정수를 더합니다. """
    return a + b

@tool
def multiply(a:int, b:int) -> int: # Type Hint
    """ 두 정수를 곱합니다. """
    return a * b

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

print("==================================================")
# print(result)

# AIMessage : LLM 이 만든 메시지 클래스 (isinstance 로 메시지 종류를 구분하기 위해 import)
from langchain_core.messages import AIMessage

for i, msg in enumerate(result["messages"]):
    print(f"{i+1}번째 메세지")
    print("타입: ", type(msg).__name__)
    # print("내용: ", msg.content)

    # HumanMessage · ToolMessage 에는 tool_calls 가 없다 → AIMessage 일 때만 꺼낸다
    # call 은 dict : {'name': 도구 이름, 'args': 전달 인자 dict, 'id': 호출 id, 'type': 'tool_call'}
    if isinstance(msg, AIMessage):
        for call in msg.tool_calls:
            print("도구 이름: ", call["name"])
            print("전달 인자: ", call["args"])

    print("==================================================")
    # print("최종 답변: ", result["messages"][-1].content)

    # ==================================================
    # 1번째 메세지
    # 타입:  HumanMessage
    # ==================================================
    # 2번째 메세지
    # 타입:  AIMessage
    # 도구 이름:  multiply
    # 전달 인자:  {'a': 33, 'b': 7}
    # 도구 이름:  add
    # 전달 인자:  {'a': 231, 'b': 4}
    # ==================================================
    # 3번째 메세지
    # 타입:  ToolMessage
    # ==================================================
    # 4번째 메세지
    # 타입:  ToolMessage
    # ==================================================
    # 5번째 메세지
    # 타입:  AIMessage
    # ==================================================