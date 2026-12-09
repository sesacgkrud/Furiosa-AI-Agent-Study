# torch14_class00_iris.py 베이스 (+ torch11_regression_01_california.py 데이터)

# [목적] class Model 을 회귀 (캘리포니아 집값) 에 쓰기
#   x : 지역별 소득 · 집 나이 · 방 수 등 8 컬럼 (20640 행) / y : 집값 중앙값 (0.15 ~ 5.0)
#   train 18576 개 / test 2064 개, 평가는 r2_score
#
# [torch14_class00_iris.py (다중 분류) 에서 바뀐 부분 -> 회귀]
#   1. fetch_california_housing() 로 데이터를 불러온다
#   2. train_test_split 에서 stratify=y 를 뺀다 (y 가 연속된 숫자라 비율을 맞출 수 없다)
#   3. y 는 정수 (torch.long) 가 아니라 torch.float32 + unsqueeze(1) -> (N, 1)
#   4. Model(8, 1) : 입력 8 컬럼, 출력 숫자 1 개 (class Model 코드는 그대로, 인자만 바뀜)
#   5. 손실 함수 nn.CrossEntropyLoss() -> nn.MSELoss()
#   6. argmax 없이 예측값 그대로 r2_score
#   (iris 의 nn.Sequential 주석 · 확인용 print 는 넣지 않았다)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score
import random

SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device :", DEVICE)

datasets = fetch_california_housing()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=337
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

class Model(nn.Module):                         # torch14_class00_iris.py 와 같은 구조
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.linear5(x)
        return x

model = Model(8, 1).to(DEVICE)                  # 입력 8 컬럼 -> 출력 1 개 (집값)

criterion = nn.MSELoss()                        # 회귀
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epochs: {}, loss: {}".format(epoch, loss))

def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

y_predict = model(x_test)
print(y_predict[0])

y_predict = y_predict.detach().cpu().numpy()    # no_grad 밖에서 예측해 기울기 기록이 있어서 .detach() 가 필요
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()
r2 = r2_score(y_test, y_predict)                # 회귀라 반올림 · argmax 없이 그대로
print("r2 :", r2)

# 최종 loss : 0.4285193085670471
# tensor([1.8313], device='cuda:0', grad_fn=<SelectBackward0>)
# [1.8313386]
# r2 : 0.6841831207275391     <- 랜덤 고정이라 다시 실행해도 같은 값
#   Day65 torch11_regression_01_california (r2 약 0.79) 와는 epoch (200 / 500) · Dropout · 데이터 분할이 달라 바로 비교하기 어렵다
