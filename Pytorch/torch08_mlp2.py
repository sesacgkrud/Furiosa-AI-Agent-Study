# torch08_mlp1.py 베이스 (+ keras08_mlp3_1.py 데이터)

# [목적] 입력 컬럼 3 개 -> 출력 2 개 다중 입력 · 다중 출력 모델을 PyTorch 로 만들기 (keras08_mlp3_1.py : 마지막 Dense(2))
#   [[10, 31, 211]] 을 넣으면 [11, 0] 이 나오는지 확인
#   Standard Scaling (dim=0) · lr=0.01 · epochs=500 은 torch08_mlp1.py 그대로 두고 꼭 바꿔야 하는 4 곳만 고쳤다 ([수정 1] ~ [수정 4])

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array([range(10), range(21,31), range(201,211)]).T
y = np.array([[1,2,3,4,5,6,7,8,9,10],
               [10,9,8,7,6,5,4,3,2,1,]]).transpose()
print(x.shape, y.shape) # (10, 3) (10, 2)

x = torch.FloatTensor(x).to(DEVICE)
print(x)
print(x.shape)
print(x.size())

# y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
y = torch.FloatTensor(y).to(DEVICE)    # [수정 1] y 가 이미 2 차원 (10, 2) 이라 unsqueeze(1) 를 빼야 한다
                                       # 넣으면 (10, 1, 2) 3 차원 -> 모델 출력과 모양이 달라 MSELoss 가 UserWarning
                                       # (Using a target size ... different to the input size) 을 내고 브로드캐스팅으로 잘못 계산
                                       # -> loss 가 8.25 에서 더 줄지 않았다
print(y.size())   # torch.Size([10, 2])

x = torch.tensor(x, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
print(x)
print(x.size())

#################### Standard Scaling ####################
x_mean = torch.mean(x, dim=0)
x_std = torch.std(x, dim=0)
x = (x - x_mean) / x_std
##########################################################

#2. 모델 구성
model = nn.Sequential(
    nn.Linear(3, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    # nn.Linear(2, 1),
    nn.Linear(2, 2),    # [수정 2] y 컬럼이 2 개 -> 마지막 층 출력도 2 (keras08_mlp3_1.py 의 마지막 Dense(2))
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

# result = model((torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean) / x_std)
# print("[10, 1.3, 0]의 예측값 :", result)
# print("[10, 1.3, 0]의 예측값 :", result.item())
result = model((torch.Tensor([[10, 31, 211]]).to(DEVICE) - x_mean) / x_std)
# [수정 3] 예측 데이터를 바뀐 x 에 맞춰 [[10, 31, 211]] 로 (keras08_mlp3_1.py 와 같다)
#          Standard Scaling 은 그대로 : 훈련 x 의 컬럼별 x_mean · x_std 로 똑같이 바꿔서 넣는다
print("[10, 31, 211]의 예측값 :", result)
print("[10, 31, 211]의 예측값 :", result.tolist())
# [수정 4] .item() -> .tolist() : 출력이 2 개 (1, 2) 라서 .item() 은 에러
#          (.item() 은 값이 1 개인 tensor 에서만 쓸 수 있다 -> 여러 개는 .tolist() 로 파이썬 리스트로 꺼낸다)

# 최종 loss : 1.5223378926811776e-13
# [10, 31, 211]의 예측값 : tensor([[ 1.1000e+01, -5.3644e-07]], device='cuda:0', grad_fn=<AddmmBackward0>)
# [10, 31, 211]의 예측값 : [[11.0, -5.364418029785156e-07]]