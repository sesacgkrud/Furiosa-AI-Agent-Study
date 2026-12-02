# torch07_deep.py 베이스 (+ keras08_mlp2_1.py 데이터)

# [목적] 입력 컬럼 3 개 -> 출력 1 개 다중 입력 모델 (MLP) 을 PyTorch 로 만들기 (keras08_mlp2_1.py : input_dim=3)
#   [[10, 1.3, 0]] 을 넣으면 10 이 나오는지 확인
#
# [torch07_deep.py 에서 바뀐 부분]
#   1. x 를 (3, 10) -> .T 로 (10, 3) 으로 바꾸고, 이미 2 차원이라 unsqueeze(1) 를 뺀다
#   2. Standard Scaling 을 dim=0 으로 컬럼별로 한다
#   3. 첫 층 입력 3 : nn.Linear(3, 5)
#   4. lr 0.1 -> 0.01 (0.1 은 발산), epochs 100 -> 500
#   5. 예측 데이터 [[10, 1.3, 0]] (1, 3)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array([[1,2,3,4,5,6,7,8,9,10],
              [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.5, 1.4, 1.3],
              [9,8,7,6,5,4,3,2,1,0]
              ])
y = np.array([1,2,3,4,5,6,7,8,9,10])
x = x.T           # (3, 10) -> (10, 3) : 행 = 데이터 10 개, 열 = 컬럼 3 개 (keras08_mlp2_1.py 와 같다)

# x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
x = torch.FloatTensor(x).to(DEVICE)    # x 는 이미 2 차원 (10, 3) 이라 unsqueeze(1) 를 빼야 한다
                                       # (넣으면 (10, 1, 3) 3 차원이 되고, .T 없이 넣으면 (3, 1, 10) -> 첫 층에서 shape 에러)
print(x)          # tensor([[ 1.0000,  1.0000,  9.0000],
                  #         [ 2.0000,  1.1000,  8.0000],
                  #         ...
                  #         [10.0000,  1.3000,  0.0000]], device='cuda:0')
print(x.shape)    # torch.Size([10, 3])
print(x.size())

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
print(y.size())

x = torch.tensor(x, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
print(x)
print(x.size())

#################### Standard Scaling ####################
# x_mean = torch.mean(x)
# x_std = torch.std(x)
x_mean = torch.mean(x, dim=0)     # 컬럼별 평균      [5.5000, 1.3300, 4.5000]
x_std = torch.std(x, dim=0)       # 컬럼별 표준편차  [3.0277, 0.1889, 3.0277]
                                  # dim=0 (행 방향으로 모아서 계산) 을 빼면 30 개 값 전체의 평균 3.78 · 표준편차 2.99 하나로
                                  # 세 컬럼을 같이 스케일링 -> 범위가 다른 컬럼(1 ~ 10 / 1 ~ 1.6 / 0 ~ 9) 이 각각 표준화되지 않는다
x = (x - x_mean) / x_std          # (10, 3) - (3,) : 컬럼마다 자기 평균 · 표준편차로 계산된다 (브로드캐스팅)
##########################################################

#2. 모델 구성
# model = nn.Linear(1, 1).to(DEVICE)
model = nn.Sequential(
    # nn.Linear(1, 5),
    nn.Linear(3, 5),    # 입력 컬럼이 3 개 -> 첫 층 입력 3 (keras 의 input_dim=3)
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
# optimizer = optim.SGD(model.parameters(), lr=0.1)
optimizer = optim.SGD(model.parameters(), lr=0.01)        # lr=0.1 은 발산 (loss 가 nan) -> 0.01 로 낮춤
                                                          # y 가 1 ~ 10 으로 커지고 층이 5 개라 기울기가 커져서 0.1 로는 한 번에 너무 많이 움직인다
                                                          # (5 번씩 실행 : 0.1 -> 모두 nan, 0.05 -> 0 ~ 11.5 들쭉날쭉, 0.01 -> 약 10)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

# epochs = 100
epochs = 500    # lr=0.01, 100 epoch 은 예측 약 9.95 ~ 9.99 -> 500 epoch 이면 10.0000 (keras08 목표 : 10.00... 까지)
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)

# result = model((torch.Tensor([[4]]).to(DEVICE) - x_mean) / x_std)
# print("4의 예측값 :", result)
# print("4의 예측값 :", result.item())

# [[10, 1.3, 0]] 예측 만들어봐
result = model((torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean) / x_std)
# 예측할 새 데이터도 컬럼 3 개짜리 2 차원 (1, 3) 으로 넣는다
# 훈련 x 와 같은 컬럼별 x_mean · x_std 로 스케일링 -> [[1.4863, -0.1589, -1.4863]] 이 모델에 들어간다
print("[10, 1.3, 0]의 예측값 :", result)
print("[10, 1.3, 0]의 예측값 :", result.item())     # 출력이 1 개 (1, 1) 라서 .item() 으로 숫자만 꺼낼 수 있다

# 최종 loss : 1.1404211722101237e-13
# [10, 1.3, 0]의 예측값 : tensor([[10.0000]], device='cuda:0', grad_fn=<AddmmBackward0>)
# [10, 1.3, 0]의 예측값 : 9.999999046325684