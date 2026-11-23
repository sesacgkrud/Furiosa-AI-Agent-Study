# f35_agent1.py
# LangChain Agent 첫 실습 (create_agent)
# [목적] f31 ~ f34 에서는 bind_tools → tool_calls 확인 → tool_map 으로 직접 실행까지 손으로 했지만,
#        create_agent 로 Agent 를 만들면 "LLM 이 도구 선택 → 도구 실행 → 결과를 다시 LLM 에 전달 → 최종 답변" 반복을 Agent 가 알아서 한다
#        "33과 7을 곱한 후 4를 더해줘" 를 보내 multiply · add 두 도구를 쓰는지 result["messages"] 로 확인
# [흐름] @tool 2 개(add · multiply) → get_llm → create_agent(model, tools, system_prompt)
#        → agent.invoke({"messages": [...]}) → result["messages"] 를 하나씩 돌며 순번 · 타입 · 내용 출력 → 최종 답변 출력
# [결과] 메시지 5 개 : HumanMessage(질문) → AIMessage(tool_calls 2 개 : multiply · add) → ToolMessage(231) → ToolMessage(235) → AIMessage(최종 답변 235)
# ※ invoke 입력 · 출력 모두 {"messages": [...]} dict 이다 (질문은 {"role": "user", "content": ...} 형태로 넣는다)

from kingkeras import get_llm
from langchain_core.tools import tool
from langchain.agents import create_agent   # LangChain 1.x 의 Agent 생성 함수 (내부는 LangGraph 그래프)

# pip install langchain

#1. 도구 정의 (@tool : 함수 이름 → 도구 이름, docstring → 도구 설명, Type Hint → 매개변수 타입)
@tool
def add(a:int, b:int) -> int:
    """ 두 정수를 더합니다. """
    return a + b

@tool
def multiply(a:int, b:int) -> int: # Type Hint
    """ 두 정수를 곱합니다. """
    return a * b

#2. 모델 · Agent 생성
llm = get_llm(max_tokens=500)   # <think> 포함 응답 1 번에 약 160~220 토큰 (아래 completion_tokens 215 · 161)
agent = create_agent(
    model = llm,                # 도구를 고르고 답변을 만드는 LLM (RNGD 의 Qwen3-8B-FP8)
    tools = [add, multiply],    # Agent 가 쓸 수 있는 도구 목록 (bind_tools 를 직접 하지 않아도 Agent 가 등록)
    system_prompt = "계산이 필요하면 도구를 사용하세요. " # Agent에게 역할과 행동 지침을 부여한다.
)

#3. Agent 실행 (도구 실행 · 결과 전달까지 끝난 전체 대화가 result["messages"] 에 쌓여서 돌아온다)
result = agent.invoke({
    "messages" : [
        {"role" : "user", "content" : "33과 7을 곱한 후 4를 더해줘."}
    ]
})

print("==================================================")
# print(result)
print("==================================================")

# print(result) 출력 (한 줄로 나오는 것을 보기 쉽게 줄바꿈 정리)
# - 2 번째 AIMessage : content 는 <think> 추론만 있고, tool_calls 에 multiply(33, 7) · add(231, 4) 두 개, finish_reason 'tool_calls'
#   (LLM 이 231 을 미리 계산해서 add 인자로 넣었다 → 두 도구를 한 번에 요청)
# - ToolMessage : Agent 가 도구를 실행한 결과, tool_call_id 로 어느 요청의 결과인지 연결된다
# - 마지막 AIMessage : finish_reason 'stop', cached_tokens 467 = 앞 대화(Prefix) 가 KV Cache 에 재사용됨 (f23 Prefix Cache)
# {
#     'messages': [
#         HumanMessage(
#             content='33과 7을 곱한 후 4를 더해줘.',
#             additional_kwargs={},
#             response_metadata={},
#             id='ad6c53a9-9309-4976-b846-fbaf88c68874'
#         ),

#         AIMessage(
#             content="<think>\nOkay, let's see. The user wants me to multiply 33 by 7 and then add 4. Hmm, first I need to handle the multiplication part. The tools provided have a multiply function that takes two integers. So I should call multiply with a=33 and b=7. Once I get the result of that, which should be 231, then I need to add 4 to it. Wait, there's also an add function. So after multiplying, I'll use add with a=231 and b=4. That should give the final answer of 235. Let me make sure I'm using the functions correctly. Yep, each step uses the appropriate tool. Alright, let's structure the tool calls accordingly.\n</think>\n\n",
#             additional_kwargs={'refusal': None},
#             response_metadata={
#                 'token_usage': {
#                     'completion_tokens': 215,
#                     'prompt_tokens': 253,
#                     'total_tokens': 468,
#                     'completion_tokens_details': {
#                         'accepted_prediction_tokens': 0,
#                         'audio_tokens': 0,
#                         'reasoning_tokens': 0,
#                         'rejected_prediction_tokens': 0
#                     },
#                     'prompt_tokens_details': {
#                         'audio_tokens': 0,
#                         'cached_tokens': 0,
#                         'cache_write_tokens': None
#                     }
#                 },
#                 'model_provider': 'openai',
#                 'model_name': 'furiosa-ai/Qwen3-8B-FP8',
#                 'system_fingerprint': None,
#                 'id': 'chat-682e10af92494c519ace8b0db32d7228',
#                 'finish_reason': 'tool_calls',
#                 'logprobs': None
#             },
#             id='lc_run--01a206d5-9edc-71cb-8b69-85f3d45e97e8-0',
#             tool_calls=[
#                 {
#                     'name': 'multiply',
#                     'args': {'a': 33, 'b': 7},
#                     'id': 'call-8ef0498430d5456c820edd020061124f',
#                     'type': 'tool_call'
#                 },
#                 {
#                     'name': 'add',
#                     'args': {'a': 231, 'b': 4},
#                     'id': 'call-51e54ae970b64f7cb58c2118e6d0935c',
#                     'type': 'tool_call'
#                 }
#             ],
#             invalid_tool_calls=[],
#             usage_metadata={
#                 'input_tokens': 253,
#                 'output_tokens': 215,
#                 'total_tokens': 468,
#                 'input_token_details': {
#                     'audio': 0,
#                     'cache_read': 0
#                 },
#                 'output_token_details': {
#                     'audio': 0,
#                     'reasoning': 0
#                 }
#             }
#         ),

#         ToolMessage(
#             content='231',
#             name='multiply',
#             id='dd194099-e153-4b5f-aa2e-0342237a5c39',
#             tool_call_id='call-8ef0498430d5456c820edd020061124f'
#         ),

#         ToolMessage(
#             content='235',
#             name='add',
#             id='22a34c59-74a3-4d5b-987c-27e66794b080',
#             tool_call_id='call-51e54ae970b64f7cb58c2118e6d0935c'
#         ),

#         AIMessage(
#             content='<think>\nOkay, let me see. The user asked to multiply 33 by 7 and then add 4. First, I called the multiply function with 33 and 7, which gave 231. Then, I used the add function with 231 and 4, resulting in 235. The final answer should be 235. I need to make sure both steps are correctly executed and the results are properly passed along. Yep, that looks right. So the final answer is 235.\n</think>\n\n33과 7을 곱한 결과는 231입니다. 그 후 4를 더하면 최종 결과는 235입니다.\n\n최종 답은 235입니다.',
#             additional_kwargs={'refusal': None},
#             response_metadata={
#                 'token_usage': {
#                     'completion_tokens': 161,
#                     'prompt_tokens': 492,
#                     'total_tokens': 653,
#                     'completion_tokens_details': {
#                         'accepted_prediction_tokens': 0,
#                         'audio_tokens': 0,
#                         'reasoning_tokens': 0,
#                         'rejected_prediction_tokens': 0
#                     },
#                     'prompt_tokens_details': {
#                         'audio_tokens': 0,
#                         'cache_write_tokens': None,
#                         'cached_tokens': 467
#                     }
#                 },
#                 'model_provider': 'openai',
#                 'model_name': 'furiosa-ai/Qwen3-8B-FP8',
#                 'system_fingerprint': None,
#                 'id': 'chat-b6d5b3dad4134bfea468f0ec23a54922',
#                 'finish_reason': 'stop',
#                 'logprobs': None
#             },
#             id='lc_run--01a206d5-a81d-759e-abf6-d3a5b756fc48-0',
#             tool_calls=[],
#             invalid_tool_calls=[],
#             usage_metadata={
#                 'input_tokens': 492,
#                 'output_tokens': 161,
#                 'total_tokens': 653,
#                 'input_token_details': {
#                     'audio': 0,
#                     'cache_read': 467
#                 },
#                 'output_token_details': {
#                     'audio': 0,
#                     'reasoning': 0
#                 }
#             }
#         )
#     ]
# }

#4. 메시지 흐름 출력 (enumerate : 순번 i 와 메시지를 같이 꺼낸다, i 는 0 부터라 i+1)
#   type(msg).__name__ : 클래스 이름 문자열 (HumanMessage · AIMessage · ToolMessage)
print("==================================================")
for i, msg in enumerate(result["messages"]):
    print(f"{i+1}번째 메세지")
    print("타입: ", type(msg).__name__)
    print("내용: ", msg.content)    # 도구를 요청한 AIMessage 는 content 에 <think> 만 있고 도구 정보는 tool_calls 에 있다 (f35_agent2)

    # 1번째 메세지
    # 타입:  HumanMessage
    # 내용:  33과 7을 곱한 후 4를 더해줘.
    # 2번째 메세지
    # 타입:  AIMessage
    # 내용:  <think>
    # Okay, let's see. The user wants me to multiply 33 by 7 and then add 4. Hmm, first I need to handle the multiplication part. The tools provided have a multiply function that takes two integers. So I should call multiply with a=33 and b=7. Once I get the result of that, which should be 231, then I need to add 4 to it. Wait, but there's also an add function. So after multiplying, I'll use the add function with a=231 and b=4. That should give the final answer of 235. Let me make sure I'm using the functions correctly. Yep, each step uses the appropriate tool. Alright, I'll structure the tool calls accordingly.
    # </think>


    # 3번째 메세지
    # 타입:  ToolMessage
    # 내용:  231
    # 4번째 메세지
    # 타입:  ToolMessage
    # 내용:  235
    # 5번째 메세지
    # 타입:  AIMessage
    # 내용:  <think>
    # Okay, let me see. The user asked to multiply 33 by 7 and then add 4. First, I called the multiply function with 33 and 7, which gave 231. Then, I used the add function with 231 and 4, resulting in 235. The final answer should be 235. I need to present that clearly.
    # </think>

    # 33과 7을 곱한 결과는 231입니다. 그 후 4를 더하면 최종 결과는 235입니다.

    # 답변: 235

    print("==================================================")

# for 문 밖 : 마지막 메시지 [-1] = 최종 답변 AIMessage, 한 번만 출력
print("최종 답변: ", result["messages"][-1].content)