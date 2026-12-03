# torch10_binary_06_cancer.py 베이스 (+ keras12_R2_RMSE_03_diabetes.py 데이터)

# [목적] 당뇨 (load_diabetes) 회귀를 PyTorch 로 하기
#   x : 나이 · 성별 · BMI · 혈압 · 혈청 수치 등 10 컬럼 (이미 평균 0 근처로 스케일된 값) / y : 1 년 뒤 당뇨 진행 정도 (25 ~ 346)
#   평가는 r2_score (결정계수) : 1 에 가까울수록 잘 맞힌 것
#   loss(mse) 는 y 단위에 따라 크기가 달라 데이터끼리 비교가 어렵지만 r2 는 비교할 수 있다
#
# [torch10_binary_06_cancer.py (이진 분류) 에서 바뀐 부분 -> 회귀]
#   1. load_diabetes() 로 데이터를 불러온다 (x (442, 10), y (442,))
#   2. train_test_split 에서 stratify=y 를 뺀다 -> y 가 연속된 숫자라 클래스 비율을 맞출 수 없다 (넣으면 ValueError)
#   3. 첫 층 입력 10 : nn.Linear(10, 64)
#   4. 마지막 nn.Sigmoid() 를 뺀다 -> 출력을 0 ~ 1 확률로 누르지 않고 숫자 그대로 내보낸다 (keras 회귀의 activation='linear')
#   5. 손실 함수 nn.BCELoss() -> nn.MSELoss() (회귀)
#   6. accuracy_score -> r2_score (반올림 torch.round 도 필요 없다)
#   StandardScaler · Adam · train / evaluate 함수는 torch10_binary_06_cancer.py 그대로

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

from sklearn.model_selection import train_test_split
from sklearn.datasets import load_diabetes
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
datasets = load_diabetes()
x = datasets.data
y = datasets.target
print(x.shape, y.shape)     # (442, 10) (442,)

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
# torch.Size([309, 10]) torch.Size([309, 1])
# torch.Size([133, 10]) torch.Size([133, 1])
# <class 'torch.Tensor'>

#################### Standard Scaling ####################
x_mean = torch.mean(x_train, dim=0)
x_std = torch.std(x_train, dim=0)
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(10, 64),     # 입력 컬럼 10 개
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

# epochs = 500
epochs = 200    # california 와 같은 500 epoch 은 과적합 -> test loss 5000 ~ 5700, r2 -0.06 ~ 0.07
                # (훈련 데이터가 309 개뿐이라 금방 외워 버린다)
                # lr=0.01 에서 3 ~ 4 번씩 실행 : 50 -> r2 0.38 ~ 0.40 / 100 -> 0.43 ~ 0.46 / 200 -> 0.44 ~ 0.47 / 500 -> 0 근처
                # (lr=0.001 로 낮춰도 0.42 ~ 0.46 으로 비슷 -> lr 은 그대로 두고 epoch 만 줄였다)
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
    y_predict = model(x_test)               # (133, 1) 예측한 숫자 그대로 (회귀라 반올림하지 않는다)
r2 = r2_score(y_test.cpu().numpy(), y_predict.cpu().numpy())    # sklearn 함수라 numpy 로 바꿔서 넣는다
print("r2 :", r2)
##################################################

# 최종 loss : 2918.64208984375
# r2 : 0.4593413472175598     <- keras12_R2_RMSE_03_diabetes.py 의 0.46 과 비슷 (데이터가 적고 특성이 약해서 r2 가 잘 오르지 않는다)
