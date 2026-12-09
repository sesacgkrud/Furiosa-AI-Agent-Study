# torch14_class00_iris.py 베이스 (+ torch10_binary_06_cancer.py 데이터)

# [목적] class Model 을 이진 분류 (유방암) 에 쓰기
#   x : 종양 크기 · 모양 등 30 컬럼 (569 행) / y : 0 (악성) 212 개 · 1 (양성) 357 개
#   train 512 개 / test 57 개 (0 : 21, 1 : 36), 평가는 accuracy_score
#
# [torch14_class00_iris.py (다중 분류) 에서 바뀐 부분 -> 이진 분류]
#   1. load_breast_cancer() 로 데이터를 불러온다
#   2. y 는 torch.float32 + unsqueeze(1) -> (N, 1) (BCELoss 는 정답도 실수형이어야 한다)
#   3. class Model 에 self.sigmoid = nn.Sigmoid() 를 추가하고 forward 마지막에 통과시킨다 -> 0 ~ 1 확률
#   4. Model(30, 1) : 입력 30 컬럼, 출력 확률 1 개
#   5. 손실 함수 nn.CrossEntropyLoss() -> nn.BCELoss()
#   6. torch.argmax 대신 torch.round 로 0.5 기준 0 / 1
#   (iris 의 nn.Sequential 주석 · 확인용 print 는 넣지 않았다)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device :", DEVICE)

datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=337,
    stratify=y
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
        self.sigmoid = nn.Sigmoid()             # 이진 분류 : 출력을 0 ~ 1 확률로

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
        x = self.sigmoid(x)                     # linear5 다음 마지막에 Sigmoid
        return x

model = Model(30, 1).to(DEVICE)                 # 입력 30 컬럼 -> 출력 1 개 (확률)

criterion = nn.BCELoss()                        # 이진 분류, criterion(예측값, 정답) 순서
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

y_predict = torch.round(y_predict)              # 0.5 기준으로 0 또는 1
print(y_predict[0])

y_predict = y_predict.detach().cpu().numpy()    # round 는 기울기 기록이 남아 있어서 .detach() 가 필요 (argmax 와 다르다)
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()
acc = accuracy_score(y_test, y_predict)
print("acc :", acc)

# 최종 loss : 0.4481864869594574
# tensor([0.], device='cuda:0', grad_fn=<SelectBackward0>)
# tensor([0.], device='cuda:0', grad_fn=<SelectBackward0>)
# [0.]
# acc : 0.9649122807017544     <- test 57 개 중 55 개 맞힘, 랜덤 고정이라 다시 실행해도 같은 값
#   마지막 train loss 는 약 0.00002 인데 test loss 는 0.448 -> 훈련 데이터에 과적합
