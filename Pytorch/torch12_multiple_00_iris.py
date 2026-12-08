# torch12_multiple_00_iris.py

# [목적] 붓꽃 데이터 (load_iris) 다중 분류를 PyTorch 로 하기
#   x : 꽃받침 · 꽃잎의 길이 · 너비 4 컬럼 (150 행) / y : 0 (setosa) · 1 (versicolor) · 2 (virginica), 50 개씩
#   평가는 loss (CrossEntropy) 와 accuracy_score
#
# [이진 분류 torch10_binary_06_cancer.py 와 다른 부분]
#   1. 마지막 층 출력이 클래스 개수 3 : nn.Linear(16, 3), 뒤에 Sigmoid · Softmax 를 붙이지 않는다
#   2. 손실 함수 nn.CrossEntropyLoss() : softmax 계산이 안에 들어 있어 모델 출력 (logit) 을 그대로 넣는다
#   3. y 는 float32 (N, 1) 이 아니라 정수 (torch.long) (N,) : 원핫 인코딩도 unsqueeze(1) 도 하지 않는다
#   4. 예측 : torch.round 대신 torch.argmax(dim=1) 로 값이 가장 큰 클래스 번호를 고른다

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device :", DEVICE)

#1. 데이터
datasets = load_iris()
x = datasets.data           # (150, 4)
y = datasets.target         # (150,)  0 · 1 · 2

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=337,
    stratify=y      # 세 클래스 비율대로 나눈다 -> train 135 개 (45 개씩), test 15 개 (5 개씩)
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)    # 클래스 번호라서 정수형, (135,)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)     # torch.long 과 torch.int64 는 같은 자료형, (15,)

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 3)    # 클래스 3 개의 점수 (logit), softmax 는 CrossEntropyLoss 안에서 계산
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()   # Sparse Categorical Cross Entropy + Softmax 기능
                                    # keras 의 sparse_categorical_crossentropy 처럼 정수 y 를 그대로 받는다 (원핫 X)
                                    # y 는 1 차원 (N,) 그대로 넣는다, unsqueeze(1) 로 (N, 1) 을 만들면 RuntimeError
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train()
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    loss.backward()
    optimizer.step() # weight 갱신

    return loss.item()

epochs = 200 # 200번의 순전파 + 역전파
for epoch in range(1, epochs+1):
    # loss = train(model, criterion, optimizer, x_train, y_train)
    # RuntimeError: expected target dtype to be Long or Byte, but got Float   <- y 를 float32 로 만들었을 때

    # y_train, y_test -> torch.long, torch.int64 로 변경
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epochs: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측 # 1번의 순전파만 (no_grad 라 기울기 기록 X, backward · step 이 없어 가중치 갱신 X)
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

y_predict = model(x_test)
print(y_predict[0])                             # 첫 번째 test 데이터의 logit 3 개 (확률이 아니라서 음수나 1 보다 큰 값도 나온다)

y_predict = torch.argmax(y_predict, dim=1)      # 행마다 가장 큰 값의 위치 = 클래스 번호, (15, 3) -> (15,)
print(y_predict[0])

y_predict = y_predict.cpu().numpy()             # argmax 결과는 정수라 기울기 기록이 없어서 .detach() 없이도 된다
# y_predict = y_predict.detach().cpu().numpy()
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()
acc = accuracy_score(y_test, y_predict)
print("acc :", acc)

# 최종 loss : 2.678192231542198e-06
# tensor([ 58.8254,  12.3462, -58.2685], device='cuda:0',
#        grad_fn=<SelectBackward0>)
# tensor(0, device='cuda:0')
# 0
# acc : 1.0

# 시드를 고정하지 않아 실행마다 값이 다르다 (5 번 실행 : acc 1.0 네 번, 0.9333 한 번 = test 15 개 중 14 개 맞힘)
# -> torch13_random_fix.py 에서 랜덤 고정
