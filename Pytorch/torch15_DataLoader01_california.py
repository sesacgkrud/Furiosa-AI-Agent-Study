# torch15_DataLoader06_cancer.py 베이스 (+ torch14_class01_california.py 데이터)

# [목적] TensorDataset · DataLoader batch 훈련을 회귀 (캘리포니아 집값) 에 쓰기
#   x : 지역별 소득 · 집 나이 · 방 수 등 8 컬럼 (20640 행) / y : 집값 중앙값 (0.15 ~ 5.0)
#   train 18576 개 / test 2064 개, batch_size=100 -> train batch 186 개 · test batch 21 개, 평가는 r2_score
#
# [torch15_DataLoader06_cancer.py (이진 분류) 에서 바뀐 부분 -> 회귀]
#   1. load_breast_cancer() -> fetch_california_housing()
#   2. train_test_split 에서 stratify=y 를 뺀다 (y 가 연속된 숫자라 비율을 맞출 수 없다)
#   3. class Model 에서 Sigmoid 를 빼고 linear5 의 값을 그대로 반환
#   4. Model(8, 1) : 입력 8 컬럼, 출력 숫자 1 개
#   5. 손실 함수 nn.BCELoss() -> nn.MSELoss()
#   6. np.round 없이 예측값 그대로 r2_score
#   (cancer 의 train_set 확인 print · 이터레이터 예제 · 확인용 print 는 넣지 않았다)

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import r2_score

SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
datasets = fetch_california_housing()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1, shuffle=True, random_state=337)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print(x_train.shape, y_train.shape)             # torch.Size([18576, 8]) torch.Size([18576, 1])
print(x_test.size(), y_test.size())             # torch.Size([2064, 8]) torch.Size([2064, 1])

from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)
print(len(train_set))                           # 18576

train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
print(len(train_loader))                        # 186 (100 개씩 185 번 + 마지막 76 개)

#2. 모델 구성
class Model(nn.Module):                         # torch15_DataLoader06_cancer.py 와 같은 구조 (Sigmoid 만 뺌)
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.silu = nn.SiLU()
        self.dropout = nn.Dropout(0.2)

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.silu(x)
        x = self.linear4(x)
        x = self.linear5(x)                     # 회귀라 마지막 값 그대로
        return x

model = Model(8, 1).to(DEVICE)                  # 입력 8 컬럼 -> 출력 1 개 (집값)

#3. 컴파일, 훈련
criterion = nn.MSELoss()                        # 회귀
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, loader):
    total_loss = 0

    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

epochs = 200
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()

    total_loss = 0

    y_predict = []
    y_test2 = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)

            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)     # test batch 21 개를 이어 붙여 (2064, 1)
    y_test2 = torch.cat(y_test2, dim=0)         # (2064, 1)

    return total_loss / len(loader), y_predict, y_test2

last_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
print('최종 Loss: ', last_loss)

y_predict = y_predict.detach().cpu().numpy()
print(y_predict[0])

y_test2 = y_test2.cpu().numpy()

r2 = r2_score(y_test2, y_predict)               # 회귀라 반올림 · argmax 없이 그대로
print("r2 :", r2)

# 최종 Loss:  0.28282286084833597
# [1.8303359]
# r2 : 0.7932102680206299     <- 랜덤 고정이라 다시 실행해도 같은 값
#   torch14_class01_california.py (r2 약 0.68, epoch 1 번 = 갱신 1 번) 보다 좋아졌다
#   batch 186 개라 epoch 1 번에 186 번 갱신 -> 200 epoch 동안 37200 번 갱신 (대신 훈련 시간은 더 오래 걸린다)
