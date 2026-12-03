# torch09_train_test2.py 베이스 (+ sklearn load_breast_cancer 데이터)

# [목적] 유방암 데이터 (load_breast_cancer) 이진 분류를 PyTorch 로 하기
#   x : 종양 크기 · 모양 등 30 컬럼 (569 행) / y : 0 (악성) · 1 (양성)
#   평가는 loss (BCE) 와 accuracy_score (정확도 : 맞힌 개수 / 전체 개수)
#
# [torch09_train_test2.py 에서 바뀐 부분]
#   1. 직접 만든 x, y 대신 load_breast_cancer() 의 data, target 을 쓴다
#   2. train_test_split 에 stratify=y : 0 / 1 비율을 train · test 에 똑같이 맞춰서 나눈다
#   3. sklearn StandardScaler 로 스케일링 (fit_transform 은 x_train, x_test 는 transform 만)
#      -> 그 뒤 torch.tensor(..., dtype=torch.float32) 로 바꾼다 (x 는 이미 2 차원 (N, 30) 이라 unsqueeze 없음, y 만 (N, 1))
#      (아래 torch.mean · torch.std Standard Scaling 은 이미 스케일된 값에 한 번 더 하는 것이라 값이 거의 바뀌지 않는다)
#   4. 모델 : nn.Linear(30, 64) 부터 쌓고 층 사이에 활성화 함수 nn.ReLU() · nn.SiLU() 를 넣는다
#      마지막 nn.Sigmoid() : 출력을 0 ~ 1 확률로 바꾼다 (keras 의 activation='sigmoid')
#   5. 손실 함수 nn.BCELoss() (keras 의 binary_crossentropy), optimizer optim.Adam (lr=0.01)
#   6. 평가 : 확률을 torch.round 로 0 / 1 로 바꾼 뒤 accuracy_score

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)
# torch : 2.15.0+cu132 사용 DEVICE : cuda

#1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    shuffle=True,
    random_state=42,
    stratify=y,         # y 의 0 / 1 비율대로 나눈다 (분류에서 사용)
)
print("x_train :", x_train)
print("x_test :", x_test)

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
# torch.Size([398, 30]) torch.Size([398, 1])
# torch.Size([171, 30]) torch.Size([171, 1])
# <class 'torch.Tensor'>

#################### Standard Scaling ####################
x_mean = torch.mean(x_train, dim=0)
x_std = torch.std(x_train, dim=0)
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(30, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.SiLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),
    nn.Sigmoid()
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.BCELoss()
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
        # loss2 = criterion(y, y_predict)
        loss2 = criterion(y_predict, y)     # BCELoss 는 (예측값, 정답) 순서가 중요하다 (MSE 와 달리 바꾸면 값이 달라짐)
                                            # 바꿔 넣으면 정답 0 / 1 에 log 를 해서 log(0) -> -100 으로 잘려 loss 가 비정상적으로 커진다

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

#################### accuracy_score ####################
with torch.no_grad():
    y_predict = model(x_test)               # Sigmoid 출력 : 0 ~ 1 사이 확률 (171, 1)
y_predict = torch.round(y_predict)          # 0.5 기준으로 반올림 -> 0 또는 1 (keras 이진 분류의 np.round 와 같다)
acc = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
# accuracy_score 는 sklearn 함수라 numpy 를 받는다 -> GPU tensor 를 .cpu().numpy() 로 바꿔서 넣는다
# (y_predict 는 no_grad 안에서 만들어 기울기 기록이 없어서 .detach() 가 필요 없다)
print("acc :", acc)                         # 맞힌 개수 / 전체 171 개
########################################################

# 최종 loss : 0.15738199651241302
# acc : 0.9766081871345029     <- test 171 개 중 167 개 맞힘 (실행마다 0.96 ~ 0.98)