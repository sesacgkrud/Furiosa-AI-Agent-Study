# torch15_DataLoader00_iris.py 베이스 (+ sklearn load_wine 데이터)

# [목적] TensorDataset · DataLoader batch 훈련을 다른 다중 분류 데이터 (와인) 에 쓰기
#   x : 알코올 · 색 등 13 컬럼 (178 행) / y : 와인 종류 0 · 1 · 2 (59 · 71 · 48 개)
#   train 160 개 / test 18 개 (6 · 7 · 5), batch_size=100 -> train batch 2 개 (100, 60 개), 평가는 accuracy_score
#
# [torch15_DataLoader00_iris.py 에서 바뀐 부분]
#   1. load_iris() -> load_wine()
#   2. Model(13, 3) : 입력 13 컬럼, 출력 3 클래스
#   y 정수형 (torch.long) · CrossEntropyLoss · np.argmax 는 iris 와 같다

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
datasets = load_wine()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1, shuffle=True, stratify=y, random_state=337)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

print(x_train.shape, y_train.shape)             # torch.Size([160, 13]) torch.Size([160])
print(x_test.size(), y_test.size())             # torch.Size([18, 13]) torch.Size([18])

from torch.utils.data import TensorDataset
from torch.utils.data import DataLoader

train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)
print(len(train_set))                           # 160

train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)
print(len(train_loader))                        # 2 (100, 60 개)

#2. 모델 구성
class Model(nn.Module):                         # torch15_DataLoader00_iris.py 와 같은 구조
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
        x = self.linear5(x)
        return x

model = Model(13, 3).to(DEVICE)                 # 입력 13 컬럼 -> 출력 3 클래스

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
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

    y_predict = torch.cat(y_predict, dim=0)     # (18, 3)
    y_test2 = torch.cat(y_test2, dim=0)         # (18,)

    return total_loss / len(loader), y_predict, y_test2

last_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
print('최종 Loss: ', last_loss)

y_predict = y_predict.detach().cpu().numpy()
print(y_predict[0])

y_predict = np.argmax(y_predict, axis=1)
print(y_predict[0])

y_test2 = y_test2.cpu().numpy()

acc = accuracy_score(y_test2, y_predict)
print("acc :", acc)

# 최종 Loss:  0.006321115884929895
# [-5.2124405 -7.2016945 12.331492 ]
# 2
# acc : 1.0     <- test 18 개 모두 맞힘, 랜덤 고정이라 다시 실행해도 같은 값
#   마지막 train loss 는 약 0.0000006 (batch 2 개 평균)
