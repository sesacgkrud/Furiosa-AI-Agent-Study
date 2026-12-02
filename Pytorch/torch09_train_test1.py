# torch09_mlp3.py 베이스 (+ keras09_train_test1.py 데이터)

# [목적] train / test 분리를 PyTorch 로 하기 (keras09_train_test1.py)
#   훈련은 x_train 으로만 하고, 평가는 한 번도 안 본 x_test 로 한다
#   훈련에 쓴 데이터로 평가하면 외운 답을 다시 맞히는 셈이라 성능을 제대로 알 수 없다
#   여기서는 7 : 3 을 손으로 잘라서 나눈다 (train 1 ~ 7 / test 8 ~ 10)
#
# [torch09_mlp3.py 에서 바뀐 부분]
#   1. x, y 대신 x_train · y_train · x_test · y_test 를 각각 tensor (N, 1) 로 바꾼다 (모두 1 차원이라 unsqueeze(1))
#   2. Standard Scaling 의 평균 · 표준편차는 x_train 으로만 구하고
#      x_test · 예측 데이터도 같은 x_mean · x_std 로 바꾼다
#      (x_test 로 평균 · 표준편차를 구하면 test 정보가 훈련에 새는 데이터 누수 -> Day09 MinMaxScaler fit / transform 과 같은 규칙)
#   3. 출력 1 개 : 마지막 층 nn.Linear(2, 1)
#   4. train 함수에는 x_train · y_train, evaluate 함수에는 x_test · y_test 를 넣는다
#   5. 예측 데이터 [[11]] (훈련 · 평가에 없던 값)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])    # 전체 데이터 (keras09 처럼 그대로 두고, 아래 train / test 만 사용)
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train = np.array([1,2,3,4,5,6,7])
y_train = np.array([1,2,3,4,5,6,7])

x_test = np.array([8,9,10])
y_test = np.array([8,9,10])

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)   # (7,) -> (7, 1)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)     # (3,) -> (3, 1)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)
print(x_train.size(), y_train.size())   # torch.Size([7, 1]) torch.Size([7, 1])
print(x_test.size(), y_test.size())     # torch.Size([3, 1]) torch.Size([3, 1])

#################### Standard Scaling ####################
x_mean = torch.mean(x_train, dim=0)     # [4.0000]  x_train 으로만 구한다
x_std = torch.std(x_train, dim=0)       # [2.1602]
x_train = (x_train - x_mean) / x_std    # [-1.3887 ~ 1.3887]
x_test = (x_test - x_mean) / x_std      # x_train 의 평균 · 표준편차로 바꾼다 -> [1.8516, 2.3146, 2.7775]
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),    # y 컬럼 1 개 -> 마지막 층 출력 1
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 500
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)     # 훈련은 train 데이터로만
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)     # 평가는 훈련에 쓰지 않은 test 데이터로
print("최종 loss :", last_loss)

with torch.no_grad():
    result = model((torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std)    # 11 도 x_train 의 x_mean · x_std 로 스케일링
print("11의 예측값 :", result)
print("11의 예측값 :", result.cpu().numpy())

# 최종 loss : 3.031649096259942e-13     <- test 데이터(8, 9, 10) 로 평가한 loss
# 11의 예측값 : tensor([[11.0000]], device='cuda:0')
# 11의 예측값 : [[10.999999]]