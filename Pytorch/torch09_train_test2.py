# torch09_train_test1.py 베이스 (+ keras09_train_test3.py 데이터)

# [목적] sklearn train_test_split 으로 train / test 를 나눠서 PyTorch 로 훈련 · 평가하기 (keras09_train_test3.py)
#   torch09_train_test1.py 는 1 ~ 7 / 8 ~ 10 을 손으로 잘랐다 -> 앞쪽만 훈련, 뒤쪽만 평가하게 되어 데이터가 치우친다
#   train_test_split 은 데이터를 섞은 뒤 비율대로 나눠 준다 (앞으로 계속 쓰는 방식)
#
# [torch09_train_test1.py 에서 바뀐 부분]
#   1. x_train · x_test · y_train · y_test 를 손으로 적지 않고 train_test_split 으로 만든다 (test_size=0.3 -> 7 : 3)
#      반환 순서 : x_train, x_test, y_train, y_test (x 2 개 다음 y 2 개)
#   2. train_test_split 결과는 numpy 배열 -> 그 다음에 tensor (N, 1) 로 바꾸고 .to(DEVICE)
#      (tensor 로 먼저 바꾸면 GPU tensor 를 sklearn 에 넣게 되어 순서가 꼬인다 -> 나누기 먼저, 변환은 나중)
#   Standard Scaling (x_train 기준) · 모델 · lr=0.01 · epochs=500 · 11 예측은 torch09_train_test1.py 그대로

import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np
from sklearn.model_selection import train_test_split

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    # train_size=0.7,
    test_size=0.3,  # 디폴트는 0.25. train_size와 합쳐서 1 이하인 건 문제 없지만 1 초과는 에러남.
    shuffle=True,   # 디폴트는 True
    random_state=42 # 지정 안하면 코드 실행될 때마다 train, test 리스트가 바뀜.
)
print("x_train :", x_train)     # x_train : [ 1  8  3 10  5  4  7]  <- 섞인 순서로 7 개 (random_state=42 라 매번 같다)
print("x_test :", x_test)       # x_test : [9 2 6]                  <- 3 개 (앞 · 중간 · 뒤가 골고루 섞였다)

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)   # (7,) -> (7, 1)
y_train = torch.FloatTensor(y_train).unsqueeze(1).to(DEVICE)
x_test = torch.FloatTensor(x_test).unsqueeze(1).to(DEVICE)     # (3,) -> (3, 1)
y_test = torch.FloatTensor(y_test).unsqueeze(1).to(DEVICE)
print(x_train.size(), y_train.size())   # torch.Size([7, 1]) torch.Size([7, 1])
print(x_test.size(), y_test.size())     # torch.Size([3, 1]) torch.Size([3, 1])

#################### Standard Scaling ####################
x_mean = torch.mean(x_train, dim=0)     # [5.4286]  섞인 x_train 7 개의 평균 (train_test1 은 1 ~ 7 이라 4.0)
x_std = torch.std(x_train, dim=0)       # [3.1015]
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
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
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

with torch.no_grad():
    result = model((torch.Tensor([[11]]).to(DEVICE) - x_mean) / x_std)
print("11의 예측값 :", result)
print("11의 예측값 :", result.cpu().numpy())

# 최종 loss : 7.579122740649855e-14     <- test 데이터(9, 2, 6) 로 평가한 loss
# 11의 예측값 : tensor([[11.0000]], device='cuda:0')
# 11의 예측값 : [[10.999999]]
