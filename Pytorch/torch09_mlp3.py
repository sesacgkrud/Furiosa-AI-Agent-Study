# torch08_mlp2.py 베이스 (+ keras08_mlp4.py 데이터)

# [목적] 입력 1 개 -> 출력 3 개 모델을 PyTorch 로 만들기 (keras08_mlp4.py : input_dim=1, 마지막 Dense(3))
#   x.shape (10,) / y.shape (10, 3) 처럼 입력과 출력의 컬럼 개수가 달라도 된다
#   x = 10 을 넣으면 y 3 개가 [11, 0, -1] 쪽으로 나오는지 확인
#
# [torch08_mlp2.py 에서 바뀐 부분]
#   1. x 는 1 차원 (10,) -> unsqueeze(1) 로 (10, 1) 을 만든다 (torch04 · torch05 처럼)
#      y 는 이미 2 차원 (10, 3) -> unsqueeze 하지 않는다
#   2. 첫 층 입력 1 : nn.Linear(1, 5)  /  마지막 층 출력 3 : nn.Linear(2, 3)
#   3. 예측 데이터 [[10]] -> (1, 1) 모양
#   4. 예측을 with torch.no_grad() 안에서 하고 .cpu().numpy() 로 numpy 배열 (1, 3) 로 꺼낸다 (아래 [예측 결과를 numpy 로 꺼내기])
#   Standard Scaling (dim=0) · lr=0.01 · epochs=500 은 torch08_mlp2.py 그대로

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array(range(10))
y = np.array([[1,2,3,4,5,6,7,8,9,10],
               [10,9,8,7,6,5,4,3,2,1,],
               [9,8,7,6,5,4,3,2,1,0]]).transpose()
print(x.shape, y.shape) # (10,) (10, 3)

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)   # x 가 1 차원 (10,) 이라 unsqueeze(1) 로 (10, 1)
print(x)
print(x.shape)    # torch.Size([10, 1])
print(x.size())

y = torch.FloatTensor(y).to(DEVICE)                # y 는 이미 2 차원 (10, 3) 이라 그대로
print(y.size())   # torch.Size([10, 3])

x = torch.tensor(x, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
print(x)
print(x.size())

#################### Standard Scaling ####################
x_mean = torch.mean(x, dim=0)   # [4.5000]  (컬럼이 1 개라 값도 1 개)
x_std = torch.std(x, dim=0)     # [3.0277]
x = (x - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(1, 5),    # 입력 컬럼 1 개 -> 첫 층 입력 1 (keras 의 input_dim=1)
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 3),    # y 컬럼 3 개 -> 마지막 층 출력 3 (keras 의 마지막 Dense(3))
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

# [예측 결과를 numpy 로 꺼내기]
#   GPU 에서 예측한 result 에 바로 .numpy() 를 쓰면 에러가 두 가지 난다
#     1) GPU tensor   -> TypeError: can't convert cuda:0 device type tensor to numpy (numpy 는 CPU 메모리만 쓴다)
#     2) 기울기 기록  -> RuntimeError: Can't call numpy() on Tensor that requires grad
#   그래서 기울기 기록을 없애고 (no_grad 또는 detach) CPU 로 옮긴 (.cpu()) 뒤에 .numpy() 를 한다
#
#   방법 1. with torch.no_grad(): 안에서 예측 -> 처음부터 기울기 기록이 없다 -> .cpu().numpy()   <- 사용
#   방법 2. 예측한 뒤 .detach().cpu().numpy() -> detach() 로 기울기 기록에서 떼어 낸 뒤 CPU 로
#           (.cpu 뒤에 괄호가 빠지면 AttributeError : .cpu() 는 함수라 () 를 붙여야 한다)

# 방법 1
with torch.no_grad():
    result = model((torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std)
# 예측 데이터 10 을 (1, 1) 2 차원 [[10]] 으로 넣고, 훈련 x 의 x_mean · x_std 로 똑같이 스케일링 -> (10 - 4.5) / 3.0277 = 1.8166
print("10의 예측값 :", result)                  # no_grad 안에서 예측해서 grad_fn 이 붙지 않는다
print("10의 예측값 :", result.cpu().numpy())    # numpy 배열 (1, 3)

# 방법 2
# result = model((torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std)
# print("10의 예측값 :", result.detach().cpu().numpy())

# 최종 loss : 6.546467469677186e-13
# 10의 예측값 : tensor([[ 1.1000e+01,  3.8743e-07, -1.0000e+00]], device='cuda:0')
# 10의 예측값 : [[ 1.0999998e+01  3.8743019e-07 -1.0000002e+00]]