# torch10_binary_06_cancer.py 베이스 (+ keras12_R2_RMSE_02_california.py 데이터)

# [목적] 캘리포니아 집값 (fetch_california_housing) 회귀를 PyTorch 로 하기
#   x : 지역별 소득 · 집 나이 · 방 수 등 8 컬럼 / y : 집값 중앙값 (단위 10 만 달러, 0.15 ~ 5.0)
#   평가는 r2_score (결정계수) : 1 에 가까울수록 잘 맞힌 것
#   loss(mse) 는 y 단위에 따라 크기가 달라 데이터끼리 비교가 어렵지만 r2 는 비교할 수 있다
#
# [torch10_binary_06_cancer.py (이진 분류) 에서 바뀐 부분 -> 회귀]
#   1. fetch_california_housing() 로 데이터를 불러온다 (x (20640, 8), y (20640,))
#   2. train_test_split 에서 stratify=y 를 뺀다 -> y 가 연속된 숫자라 클래스 비율을 맞출 수 없다 (넣으면 ValueError)
#   3. 첫 층 입력 8 : nn.Linear(8, 64)
#   4. 마지막 nn.Sigmoid() 를 뺀다 -> 출력을 0 ~ 1 확률로 누르지 않고 숫자 그대로 내보낸다 (keras 회귀의 activation='linear')
#   5. 손실 함수 nn.BCELoss() -> nn.MSELoss() (회귀)
#   6. accuracy_score -> r2_score (반올림 torch.round 도 필요 없다)
#   StandardScaler · Adam · train / evaluate 함수는 torch10_binary_06_cancer.py 그대로

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.datasets import fetch_california_housing
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
datasets = fetch_california_housing()   # 처음 실행할 때 인터넷에서 내려받아 ~/scikit_learn_data 에 저장, 다음부터는 저장된 파일을 쓴다
x = datasets.data
y = datasets.target
print(x.shape, y.shape)     # (20640, 8) (20640,)

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    shuffle=True,
    random_state=42,
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("==============================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(x_test.size(), y_test.size())
print(type(x_train))
print("==============================")

# torch.float32
# torch.Size([14448, 8]) torch.Size([14448, 1])
# torch.Size([6192, 8]) torch.Size([6192, 1])
# <class 'torch.Tensor'>

#################### Standard Scaling ####################
x_mean = torch.mean(x_train, dim=0)
x_std = torch.std(x_train, dim=0)
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(8, 64),     # 입력 컬럼 8 개
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.SiLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),       # 회귀 : Sigmoid 없이 출력 1 개를 그대로
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 500
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y_predict, y)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

#################### r2_score ####################
with torch.no_grad():
    y_predict = model(x_test)               # (6192, 1) 예측한 숫자 그대로 (회귀라 반올림하지 않는다)
r2 = r2_score(y_test.cpu().numpy(), y_predict.cpu().numpy())    # sklearn 함수라 numpy 로 바꿔서 넣는다
print("r2 :", r2)
##################################################

# 최종 loss : 0.27773621678352356
# r2 : 0.7883979082107544     <- 3 번 더 실행해도 0.79 ~ 0.80
