# torch05_scale.py 베이스

# [목적] nn.Linear(1, 1) 한 층 모델을 nn.Sequential 로 여러 층 쌓은 깊은 모델로 바꾸기 (keras 의 Sequential + Dense 여러 개)
#   nn.Sequential(층1, 층2, ...) : 넣은 순서대로 층을 연결한다
#   nn.Linear(입력 수, 출력 수) : 앞 층의 출력 수 = 다음 층의 입력 수 (1 -> 5 -> 4 -> 3 -> 2 -> 1)
#   -> keras 처럼 앞 층 크기를 자동으로 맞춰 주지 않아서 입력 수를 직접 적어야 한다
#   .to(DEVICE) 는 Sequential 전체에 한 번만 붙이면 모든 층의 가중치가 GPU 로 간다
#   데이터 · Standard Scaling · lr=0.1 · epochs=100 · 훈련 / 평가 / 예측 코드는 torch05_scale.py 그대로

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array([1,2,3])
y = np.array([1,2,3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
print(x)
print(x.shape)
print(x.size())

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
print(y.size())

x = torch.tensor(x, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
print(x)
print(x.size())

#################### Standard Scaling ####################
x_mean = torch.mean(x)
x_std = torch.std(x)
x = (x - x_mean) / x_std
##########################################################

#2. 모델 구성
# model = nn.Linear(1, 1).to(DEVICE)
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.1)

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

result = model((torch.Tensor([[4]]).to(DEVICE) - x_mean) / x_std)
print("4의 예측값 :", result)
print("4의 예측값 :", result.item())

# 최종 loss : 1.3570049304689746e-05
# 4의 예측값 : tensor([[3.9930]], device='cuda:0', grad_fn=<AddmmBackward0>)
# 4의 예측값 : 3.9929680824279785