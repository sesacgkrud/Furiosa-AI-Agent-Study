# torch04_1.py 베이스

# [목적] torch04_1.py 의 선형 회귀(훈련 · 평가 · 예측) 를 GPU 에서 실행하기
#   torch04_1.py 와 달라진 부분은 데이터 · 모델 · 예측할 새 데이터를 .to(DEVICE) 로 같은 장치에 올리는 것뿐이다
#
# [장치 지정]
#   USE_CUDA = torch.cuda.is_available()                    : GPU 를 쓸 수 있으면 True
#   DEVICE = torch.device("cuda" if USE_CUDA else "cpu")    : 쓸 장치를 torch.device 객체로 만든다
#                                                             (torch03 의 문자열 device 와 같은 역할)
#   tensor.to(DEVICE) : tensor 를 DEVICE 로 옮긴다 (DEVICE 가 cuda 면 torch02 의 .cuda() 와 같다)
#   model.to(DEVICE)  : 모델의 가중치(w, b) 를 DEVICE 로 옮긴다
#   -> 연산하는 tensor 와 모델은 같은 장치에 있어야 한다
#      예측할 새 데이터 torch.Tensor([[4]]) 도 .to(DEVICE) 를 붙여야 한다
#      (빼면 [[4]] 는 cpu, 모델은 cuda:0 이라 RuntimeError: Expected all tensors to be on the same device)
#   -> GPU 에 있는 tensor 는 출력에 device='cuda:0' 이 붙는다

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE) # torch : 2.15.0+cu132 사용 DEVICE : cuda

#1. 데이터
x = np.array([1,2,3])
y = np.array([1,2,3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE) # GPU 로 옮긴다
print(x)          # tensor([[1.],
                  #         [2.],
                  #         [3.]], device='cuda:0')
print(x.shape)
print(x.size())

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
print(y.size())

x = torch.tensor(x, dtype=torch.float32)    # GPU tensor 를 넣으면 결과도 GPU (cuda:0) 에 있다
y = torch.tensor(y, dtype=torch.float32)
print(x)
print(x.size())

#2. 모델 구성
model = nn.Linear(1, 1).to(DEVICE)  # 모델 가중치(w, b) 도 GPU 로 옮긴다

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)

result = model(torch.Tensor([[4]]).to(DEVICE))  # 예측할 새 데이터도 모델과 같은 GPU 로 옮긴다
print("4의 예측값 :", result)
print("4의 예측값 :", result.item())

# 최종 loss : 0.025475092232227325
# 4의 예측값 : tensor([[3.6799]], device='cuda:0', grad_fn=<AddmmBackward0>)
# 4의 예측값 : 3.6798503398895264
# -> 결과 tensor 도 GPU 에 있다 (device='cuda:0'), .item() 은 장치와 상관없이 파이썬 숫자로 꺼낸다
