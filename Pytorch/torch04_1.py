# torch04_1.py
#
# [목적] keras 로 하던 선형 회귀(keras1/keras01.py : x = [1,2,3], y = [1,2,3]) 를 PyTorch 로 똑같이 만들기
#   keras 와 PyTorch 를 줄마다 비교하며 데이터 -> 모델 -> loss · optimizer -> 훈련 순서로 작성
#
# [데이터] numpy 배열을 torch tensor 로 바꾸고 (3,) -> (3, 1) 2 차원으로 만든다
#   - nn.Linear 는 (데이터 개수, 입력 특성 개수) 모양을 받는다 -> x 를 (3, 1) 로 만들어야 한다
#   - .unsqueeze(1) : 1 번 축에 크기 1 인 차원을 끼워 넣는다 (3,) -> (3, 1)
#   - torch.FloatTensor(x)                   : 예전 방식, float32 tensor 로 바꾼다
#   - torch.tensor(x, dtype=torch.float32)   : 요즘 방식, dtype 을 직접 적는다
#     여기서는 두 방식을 비교하려고 FloatTensor 로 만든 x (이미 tensor) 를 torch.tensor 에 다시 넣는다
#     -> 결과는 같지만 UserWarning 이 나온다 (tensor 를 복사할 때는 x.detach().clone() 권장)
#     -> numpy 배열을 바로 torch.tensor(x, dtype=torch.float32) 로 바꾸면 경고가 나오지 않는다
#
# [모델 · 컴파일]
#   keras                                       PyTorch
#   Dense(1, input_dim=1)  (출력, 입력 순서)    nn.Linear(1, 1)  (입력, 출력 순서)
#   loss="mse"                                  criterion = nn.MSELoss()
#   optimizer="adam"                            optimizer = optim.SGD(model.parameters(), lr=0.01)
#
# [훈련] keras 는 model.fit 한 줄, PyTorch 는 1 epoch 의 과정을 train 함수로 직접 적고 for 문으로 반복한다
#   optimizer.zero_grad() : 이전 epoch 에서 계산한 기울기(gradient) 를 0 으로 초기화 (안 하면 누적된다)
#   hypothesis = model(x) : 순전파, 예측값 계산
#   loss = criterion(...) : 예측값과 y 의 차이(mse) 계산
#   loss.backward()       : 역전파, loss 를 줄이는 방향의 기울기 계산
#   optimizer.step()      : 기울기로 가중치(w, b) 갱신
#   loss.item()           : tensor 에 들어 있는 loss 값을 파이썬 숫자로 꺼낸다
#
# [평가 · 예측] (Day63 추가) keras 의 model.evaluate · model.predict 를 직접 만든다
#   model.train()          : 훈련 모드 (기본값이라 train 함수에서는 주석 처리)
#   model.eval()           : 평가 모드 -> Dropout 은 끄고, BatchNormalization 은 훈련 때 모아 둔 평균 · 분산 사용
#   with torch.no_grad():  : 블록 안에서만 기울기 계산 기록을 끈다 (평가 때는 가중치를 갱신하지 않으므로)
#                            -> 메모리를 덜 쓰고 빠르다, 블록이 끝나면 자동으로 다시 켜진다
#   model(torch.Tensor([[4]])) : 새 데이터 4 를 (1, 1) 모양으로 넣어 예측, .item() 으로 숫자만 꺼낸다

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

#1. 데이터
x = np.array([1,2,3])
y = np.array([1,2,3])

# x = torch.FloatTensor(x)
# print(x)        # tensor([1., 2., 3.]
# print(x.shape)  # torch.Size([3])
# print(x.size()) # torch.Size([3])

x = torch.FloatTensor(x).unsqueeze(1) # 1차원 늘어나게 해줌
print(x)          # tensor([[1.],
                  #         [2.],
                  #         [3.]])
print(x.shape)    # torch.Size([3, 1])
print(x.size())   # torch.Size([3, 1])

y = torch.FloatTensor(y).unsqueeze(1)
print(y.size())   # torch.Size([3, 1])

# 요즘에는 이렇게 사용한다.
x = torch.tensor(x, dtype=torch.float32)    # x 가 이미 tensor 라서 UserWarning (비교용)
y = torch.tensor(y, dtype=torch.float32)
print(x)          # tensor([[1.],
                  #         [2.],
                  #         [3.]])
print(x.size())   # torch.Size([3, 1])

#2. 모델 구성
# model = Sequential()
# model.add(Dense(1, input_dim=1))  # Output, Input
model = nn.Linear(1, 1)             # 위 코드와 동일, torch는 Input, Output

#3. 컴파일, 훈련
# model.compile(loss="mse", optimizer="adam")
criterion = nn.MSELoss()            # 위 코드와 동일
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    # model.train()         # default (훈련 모드)
    optimizer.zero_grad()

    hypothesis = model(x)

    # 역전파 계산 영역
    loss = criterion(hypothesis, y)  # loss=mse() -> ∑(y-hypothesis)^2/n
    loss.backward()                  # 기울기(gradient) 값까지만 계산
    optimizer.step()                 # 가중치 갱신이 들어간다

    return loss.item()               # 여기까지 1 epoch

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))

# epoch: 1, loss: 1.470986008644104
# epoch: 2, loss: 1.163319706916809
# ...
# epoch: 100, loss: 0.002534495433792472
# -> loss 가 epoch 마다 줄어든다 (시드를 고정하지 않아 가중치 초기값에 따라 실행마다 값이 조금씩 다르다)

#4. 평가, 예측
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval() # 평가 모드 -> DropOut과 BatchNormalization 배제

    with torch.no_grad():                   # 이 블록 안에서는 기울기 계산 기록을 하지 않는다
        y_predict = model(x)
        loss2 = criterion(y, y_predict)     # PyTorch loss 인자 순서는 (예측값, 정답), MSE 는 순서를 바꿔도 값이 같다

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)

result = model(torch.Tensor([[4]]))         # no_grad 밖에서 예측해서 결과에 grad_fn 이 붙는다
print("4의 예측값 :", result)
print("4의 예측값 :", result.item())

# 최종 loss : 0.04876906797289848
# 4의 예측값 : tensor([[3.5571]], grad_fn=<AddmmBackward0>)
# 4의 예측값 : 3.557054042816162
# -> 위 epoch 출력과는 다른 실행의 결과 (시드를 고정하지 않아 실행마다 값이 다르다)
