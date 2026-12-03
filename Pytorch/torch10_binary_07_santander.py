# torch10_binary_06_cancer.py 베이스 (+ keras28_Scaler07_santander.py 데이터)

# [목적] Kaggle 산탄데르 (Santander Customer Transaction Prediction) 이진 분류를 PyTorch 로 하기
#   train.csv : 200,000 행, 컬럼 200 개 (var_0 ~ var_199) + target (0 / 1)
#   target 비율 0 : 1 = 179,902 : 20,098 (약 9 : 1) -> 전부 0 으로 찍어도 acc 약 0.90 이라 0.90 보다 높아야 의미가 있다
#
# [torch10_binary_06_cancer.py 에서 바뀐 부분]
#   1. load_breast_cancer() 대신 pandas 로 train.csv 를 읽는다 (index_col=0 : ID_code 를 인덱스로)
#      경로는 WSL 에서 보이는 C 드라이브 경로 /mnt/c/... (keras 코드의 c:/furiosa_study/... 와 같은 폴더)
#   2. x = target 을 뺀 200 컬럼, y = target
#      train_test_split 결과 y 는 pandas Series -> .values 로 numpy 로 꺼낸 뒤 tensor 로 바꾼다
#   3. 첫 층 입력 200 : nn.Linear(200, 64)
#   train_test_split (stratify=y) · StandardScaler · BCELoss · Adam · accuracy_score 는 torch10_binary_06_cancer.py 그대로

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
import pandas as pd

from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
path = '/mnt/c/furiosa_study/_data/kaggle_santander/'
train_csv = pd.read_csv(path + 'train.csv', index_col=0)
print(train_csv.shape)                      # (200000, 201)

x = train_csv.drop(['target'], axis=1)      # (200000, 200)
y = train_csv['target']                     # (200000,)
print(y.value_counts())                     # 0 : 179902 / 1 : 20098

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    test_size=0.3,
    shuffle=True,
    random_state=42,
    stratify=y,         # 0 / 1 비율 (9 : 1) 을 train · test 에 똑같이 맞춰서 나눈다
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)    # Series -> .values (numpy) -> tensor (N, 1)
y_test = torch.tensor(y_test.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print("==============================")
print(x_train.dtype)
print(x_train.shape, y_train.shape)
print(x_test.size(), y_test.size())
print(type(x_train))
print("==============================")

# torch.float32
# torch.Size([140000, 200]) torch.Size([140000, 1])
# torch.Size([60000, 200]) torch.Size([60000, 1])
# <class 'torch.Tensor'>

#################### Standard Scaling ####################
x_mean = torch.mean(x_train, dim=0)
x_std = torch.std(x_train, dim=0)
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(200, 64),     # 입력 컬럼 200 개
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
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.Adam(model.parameters(), lr=0.001)    # cancer 설정 (lr=0.01, 500 epoch) 그대로는 과적합
                                                        # -> train loss 0.09 ~ 0.14 인데 test loss 1.2 ~ 2.4, acc 0.88 ~ 0.89 (전부 0 으로 찍은 0.90 보다 낮다)
                                                        # lr 을 0.001 로 낮추고 epoch 을 줄였다

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

# epochs = 500
epochs = 200    # (2 번씩 실행, lr=0.001) 100 -> acc 0.8995 (아직 덜 배움) / 200 -> 0.909 / 300 -> 0.908 (다시 과적합 시작)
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

#################### accuracy_score ####################
with torch.no_grad():
    y_predict = model(x_test)               # (60000, 1) 확률
y_predict = torch.round(y_predict)
acc = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
print("acc :", acc)
########################################################

# 최종 loss : 0.2435910999774933
# acc : 0.9099666666666667     <- 전부 0 으로 찍은 0.90 보다 약간 높다 (실행마다 0.900 ~ 0.910)
