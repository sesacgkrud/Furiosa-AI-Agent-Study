# f37_config.py 베이스

# [목적] 도구 실행 중 에러가 나는 질문("10을 0으로 나눠줘") 을 보내 Agent 가 에러를 어떻게 다루는지 확인하고,
#        try / except 로 예외를 잡아 프로그램이 멈추지 않게 한다
# [흐름] @tool 4 개 → create_agent(system_prompt 에 "실패하면 오류를 설명") → try : invoke → 메시지 흐름 · 최종 답변 출력
#        → except ValueError / Exception : 오류 종류와 내용 출력
# ※ LLM 이 0 으로 나눌 수 없다는 걸 알고 divide 를 부르지 않고 직접 답하는 경우가 많다 → 이때는 예외 없이 정상 출력
#   LLM 이 divide(10, 0) 을 부르면 ZeroDivisionError → "실행 오류:  ZeroDivisionError division by zero" 출력
# ※ ZeroDivisionError 는 ValueError 의 자식이 아니라서 except ValueError 가 아닌 except Exception 에서 잡힌다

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
    system_prompt = (
        "계산이 필요하면 도구를 사용하세요. " # Agent에게 역할과 행동 지침을 부여한다. (문자열이 붙으므로 끝에 공백)
        "도구 실행에 실패하면 오류를 설명하세요. "
    )
)

#4. 질문 1 개 (0 으로 나누기 → divide 를 부르면 ZeroDivisionError)
question = "10을 0으로 나눠줘"

# 도구 실행 중 예외가 나면 Agent 가 그대로 다시 발생시킨다 (인자 타입 · 개수 오류만 ToolMessage 로 바꿔 LLM 에 돌려줌)
# → try 로 감싸서 프로그램이 멈추지 않고 오류 내용을 출력하게 한다
try:
    result = agent.invoke(
        {
        "messages" : [
            {"role" : "user", "content" : question}
            ]
        },
        # config={"recursion_limit" : 2}   # Agent 반복 단계 수 제한 (너무 작으면 GraphRecursionError)
                                           # 2 로 켜면 GraphRecursionError → 아래 except Exception 에서 잡혀 "실행 오류:" 로 출력된다
                                           # (f37 에서 2 · 3 은 에러, 4 부터 정상)
    )

    # 메시지 흐름 : 1 HumanMessage(질문) → 2 AIMessage(tool_calls) → 3 ToolMessage(도구 실행 결과) → 4 AIMessage(최종 답변)
    # (아래 실행 결과처럼 LLM 이 도구를 부르지 않고 바로 답하면 HumanMessage → AIMessage 2 개뿐)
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

except ValueError as e:                               # 값이 잘못됐을 때 (예: int("abc"))
    print("계산 오류: ", e)
except Exception as e:                                # 그 밖의 모든 예외 (10 / 0 → ZeroDivisionError 는 여기서 잡힘)
    print("실행 오류: ", type(e).__name__, e)

# 1번째 메세지
# 타입:  HumanMessage
# ==================================================
# 2번째 메세지
# 타입:  AIMessage
# ==================================================
# 최종 답변:  <think>
# Okay, the user is asking to divide 10 by 0. Let me think about this. Division by zero is undefined in mathematics. The functions provided include a divide function that takes two integers. But if I call divide with a=10 and b=0, it would result in an error. I should check if the tools handle this case. However, the user's instruction says if the tool execution fails, I should explain the error. So, even though the function might not handle it, I need to point out that dividing by zero is impossible. Therefore, I should respond by explaining that division by zero is undefined rather than calling the divide function.
# </think>

# 10을 0으로 나눌 수 없습니다. 수학적으로 0으로 나누는 것은 정의되지 않은 연산입니다.