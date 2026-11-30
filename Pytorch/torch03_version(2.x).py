# torch03_version(2.x).py
#
# [목적] torch 2.x 의 torch.set_default_device(device) 로 tensor · 모델을 처음부터 GPU 에 만들기
#   - torch02_device.py 처럼 tensor 마다 .cuda() 를 붙이지 않아도
#     set_default_device 아래에서 만드는 tensor · 모델(nn.Linear 의 가중치) 이 모두 device 에 만들어진다
#   - device = "cuda" if torch.cuda.is_available() else "cpu"
#     -> GPU 가 있으면 GPU, 없으면 CPU 를 쓰도록 한 줄로 정해 두는 방법
#   - set_default_device 줄을 주석 처리하면 기본 장치가 CPU 라서 아래 출력이 모두 cpu 로 나온다
#   - nn.Linear(1, 1) : 입력 1 개, 출력 1 개인 층 -> y = wx + b (keras 의 Dense(1, input_dim=1))

import torch
import torch.nn as nn

device = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_default_device(device)    # 아래부터 GPU 연산, 주석 처리하면 아래 출력문 모두 "cpu" 로 출력

#1. 데이터
x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

#2. 모델 구성
model = nn.Linear(1, 1) # y = wx + b
hypothesis = model(x)   # 모델에 x 를 넣어 나온 예측값

print(x.device)             # cuda:0 -> "0"의 의미 : 0번째 GPU
print(y.device)             # cuda:0 -> "0"의 의미 : 0번째 GPU
print(hypothesis.device)    # cuda:0 -> "0"의 의미 : 0번째 GPU
