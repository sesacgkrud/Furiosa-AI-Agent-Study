# f38_agent_error.py 베이스

# [목적] f35 ~ f38 에서 배운 create_agent · 도구 4 개 · recursion_limit · try / except 를 모아 만든 계산 Agent 미니 프로젝트
#        while 문 + input() 으로 사용자가 질문을 계속 입력하면 Agent 가 도구로 계산해 답하고, q 를 입력하면 종료
# [흐름] @tool 4 개 → create_agent(역할 · 단계 순서 · 오류 설명을 담은 system_prompt)
#        → run_agent(question) 함수 : invoke(config recursion_limit 20) → 호출한 도구 이름 · 인자 출력 → 최종 답변 출력
#        → while True : input → q 이면 break / 빈 입력이면 continue / 그 외 try : run_agent, except : 오류 출력 후 다음 질문
# ※ 질문마다 invoke 를 새로 하므로 앞 질문의 대화는 기억하지 않는다 ("그 결과에 2를 곱해줘" 처럼 이어서 물으면 앞 결과를 모른다)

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
llm = get_llm(max_tokens=500)   # <think> 포함 응답 1 번에 약 100~220 토큰이라 500 이면 충분
tools = [add, subtract, multiply, divide]

#3. Agent 생성 (도구 호출 → 실행 → 결과를 다시 LLM 에 넘기는 반복을 Agent 가 알아서 한다)
agent = create_agent(
    model = llm,
    tools = tools,
    # 문자열 안의 \ (줄 이음) : 한 문자열로 이어지지만 다음 줄 앞의 들여쓰기 공백도 문자열에 그대로 들어간다 (LLM 동작에는 영향 거의 없음)
    system_prompt = (
        "당신은 계산 전문 Agent 입니다. \
        계산이 필요하면 등록된 도구를 사용하세요. \
        여러 단계의 계산은 순서대로 수행하세요. \
        계산 오류가 발생하면 사용자에게 설명하세요. "
    )
)

#4. Agent 함수 : 질문 1 개를 Agent 에 보내고 도구 호출 내역 · 최종 답변을 출력한 뒤 result 를 돌려준다
def run_agent(question):
    print("\n사용자 질문: ", question)
    print("==============================")

    result = agent.invoke(
        {
        "messages" : [
            {"role" : "user", "content" : question}
            ]
        },
        config={"recursion_limit" : 20}    # 여러 단계 계산도 충분하도록 20 (f37 : 도구 3 개를 한 번에 부르면 4 부터 정상)
    )

    # 메시지 흐름 : 1 HumanMessage(질문) → 2 AIMessage(tool_calls) → 3 ToolMessage(도구 실행 결과) → 4 AIMessage(최종 답변)
    # 이번에는 순번 · 타입은 빼고, AIMessage 의 tool_calls(호출한 도구 이름 · 전달 인자) 만 출력 (i 는 쓰지 않음)
    for i, msg in enumerate(result["messages"]):

        if isinstance(msg, AIMessage):
            for call in msg.tool_calls:
                print("도구 이름: ", call["name"])
                print("전달 인자: ", call["args"])

    print("==================================================")
    print("최종 답변: ", result["messages"][-1].content)

    return result

#5. 사용자 입력 반복 (while True : break 를 만날 때까지 계속 질문을 받는다)
while True:
    question = input("\n계산할 질문을 입력하세요. (종료: q) : ")

    # .lower() : Q 를 입력해도 종료 (앞뒤 공백이 있는 " q" 는 종료되지 않고 질문으로 처리된다)
    if question.lower() == "q":
        print("Agent 종료")
        break

    # .strip() 으로 공백을 지웠을 때 빈 문자열이면(Enter 만 입력) Agent 를 부르지 않고 다시 입력받는다
    if not question.strip():
        continue

    # 0 으로 나누기(ZeroDivisionError) · GraphRecursionError · 서버 연결 오류 등이 나도 프로그램이 멈추지 않고 다음 질문을 받는다 (f38)
    try:
        run_agent(question)
    except Exception as e:
        print("오류 발생: ", type(e).__name__, e)

# 실행 예 (입력 : "10을 0으로 나눠서 2를 더해줘" → Enter 만 → q)
# 계산할 질문을 입력하세요. (종료: q) : 10을 0으로 나눠서 2를 더해줘
#
# 사용자 질문:  10을 0으로 나눠서 2를 더해줘
# ==============================
# ==================================================
# 최종 답변:  <think>
# Okay, let's see. The user wants to divide 10 by 0 and then add 2. Hmm, wait, dividing by zero is not allowed in math. ...
# </think>
# 10을 0으로 나눌 수 없습니다. 나눗셈에서 0으로 나누는 것은 정의되지 않은 수학적 연산입니다. ...
# 계산할 질문을 입력하세요. (종료: q) :          ← Enter 만 입력 → continue
# 계산할 질문을 입력하세요. (종료: q) : q
# Agent 종료
# (LLM 이 도구를 부르지 않고 직접 답해서 "도구 이름:" 출력이 없다)
