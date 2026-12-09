# torch14_class00_iris.py 베이스 (+ sklearn load_wine 데이터)

# [목적] class Model 을 다른 다중 분류 데이터 (와인) 에 쓰기
#   x : 알코올 · 색 등 13 컬럼 (178 행) / y : 와인 종류 0 · 1 · 2 (59 · 71 · 48 개)
#   train 160 개 / test 18 개 (6 · 7 · 5), 평가는 accuracy_score
#
# [torch14_class00_iris.py 에서 바뀐 부분]
#   1. load_iris() -> load_wine()
#   2. Model(13, 3) : 입력 13 컬럼, 출력 3 클래스
#   y 정수형 (torch.long) · CrossEntropyLoss · argmax 는 iris 와 같다
#   (iris 의 nn.Sequential 주석 · 확인용 print 는 넣지 않았다)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_wine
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

datasets = load_wine()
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
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.long).to(DEVICE)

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

model = Model(13, 3).to(DEVICE)                 # 입력 13 컬럼 -> 출력 3 클래스

criterion = nn.CrossEntropyLoss()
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

y_predict = torch.argmax(y_predict, dim=1)
print(y_predict[0])

y_predict = y_predict.detach().cpu().numpy()    # argmax 결과라 .detach() 는 없어도 되지만 붙여도 같다
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()
acc = accuracy_score(y_test, y_predict)
print("acc :", acc)

# 최종 loss : 6.214612221810967e-05
# tensor([-10.1490,  -4.7839,  17.2259], device='cuda:0',
#        grad_fn=<SelectBackward0>)
# tensor(2, device='cuda:0')
# 2
# acc : 1.0     <- test 18 개 모두 맞힘, 랜덤 고정이라 다시 실행해도 같은 값
