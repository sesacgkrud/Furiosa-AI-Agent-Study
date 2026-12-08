# torch12_multiple_00_iris.py 베이스 (+ 랜덤 고정)

# [목적] 랜덤 시드를 고정해서 실행할 때마다 같은 결과가 나오게 하기 (재현성)
#   torch12_multiple_00_iris.py 는 train_test_split 의 random_state 만 고정해서 데이터는 똑같이 나뉘지만
#   nn.Linear 의 가중치 초기값이 실행마다 랜덤이라 loss · acc 가 매번 달랐다
#
# [torch12_multiple_00_iris.py 에서 바뀐 부분]
#   1. import random 추가
#   2. 모델을 만들기 전 (파일 맨 위) 에 SEED 로 파이썬 · numpy · torch 의 랜덤을 모두 고정
#      가중치 초기값은 nn.Linear 를 만드는 순간 정해지므로 모델 구성보다 먼저 고정해야 한다
#   데이터 · 모델 · 훈련 · 평가 코드는 그대로 (설명은 torch12_multiple_00_iris.py 주석)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

########## 랜덤 고정 ##########
SEED = 333                      # 숫자는 아무 값이나 된다, 같은 값이면 같은 랜덤이 나온다
random.seed(SEED)               # 파이썬 random 모듈
np.random.seed(SEED)            # numpy 랜덤
torch.manual_seed(SEED)         # torch 랜덤 (이 파일에서는 nn.Linear 가중치 초기값에 영향)
torch.cuda.manual_seed(SEED)    # GPU (cuda) 에서 만드는 랜덤
##############################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device :", DEVICE)

#1. 데이터
datasets = load_iris()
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
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 3)
).to(DEVICE)

#3. 컴파일, 훈련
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

#4. 평가, 예측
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

y_predict = y_predict.cpu().numpy()
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()
acc = accuracy_score(y_test, y_predict)
print("acc :", acc)

# 5 번 실행해도 아래 값이 똑같이 나온다 (SEED = 333)
# 최종 loss : 7.120389909687219e-06
# tensor([ 45.7467,  16.7776, -74.2257], device='cuda:0',
#        grad_fn=<SelectBackward0>)
# tensor(0, device='cuda:0')
# 0
# acc : 1.0
