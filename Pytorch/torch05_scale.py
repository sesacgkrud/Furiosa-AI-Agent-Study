# torch04_2_gpu.py 베이스

# [목적] x 에 Standard Scaling (표준화) 을 직접 적용해서 훈련하기
#   Standard Scaling : (x - 평균) / 표준편차 -> 평균 0, 표준편차 1 로 맞춘다
#   x = [1, 2, 3] -> 평균 2, 표준편차 1 -> [-1, 0, 1]
#
# [스케일링 규칙]
#   - 평균 · 표준편차는 훈련 데이터 x 로 한 번만 구하고 (x_mean, x_std)
#     예측할 새 데이터(4) 도 같은 x_mean · x_std 로 바꿔서 넣는다 (sklearn 의 fit -> transform 과 같은 순서)
#     -> 4 는 (4 - 2) / 1 = 2 로 바뀌어 모델에 들어간다
#   - y 는 스케일링하지 않았다 -> 예측값이 원래 단위(4 근처) 로 바로 나온다
#   - torch.std 는 기본으로 n - 1 로 나눈다 (표본 표준편차)
#     sklearn StandardScaler 는 n 으로 나눈다 -> 같게 하려면 torch.std(x, correction=0)
#   - torch.mean(x) · torch.std(x) 는 전체 원소의 평균이다. 컬럼이 여러 개면 컬럼마다 구해야 해서 dim=0 을 넣는다
#
# [learning rate 수정] lr=0.01 -> 0.1
#   - lr=0.01 로 스케일링하면 오히려 결과가 나빴다 (최종 loss 약 0.03 ~ 0.1, 4 예측 약 3.3 ~ 3.7)
#     -> 스케일링으로 x 가 [-1, 0, 1] 로 작아져서 w 가 한 번에 움직이는 양이 줄고
#        y 의 평균(2) 을 맞출 b 도 lr=0.01 로는 100 epoch 안에 다 가지 못했다
#   - 스케일링한 데이터는 값의 범위가 일정해서 lr 을 크게 해도 발산하지 않는다
#     -> lr=0.1 로 키우면 같은 100 epoch 에 loss 가 거의 0, 4 예측이 4.0 에 가까워진다
#     (lr 별 3 번 실행 결과 : 0.05 -> 3.996 ~ 3.998, 0.1 -> 3.99999, 0.3 -> 4.0)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)

#1. 데이터
x = np.array([1,2,3])
y = np.array([1,2,3])

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)
print(x)
print(x.shape)
print(x.size())

y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)
print(y.size())

x = torch.tensor(x, dtype=torch.float32)
y = torch.tensor(y, dtype=torch.float32)
print(x)
print(x.size())

#################### Standard Scaling ####################
x_mean = torch.mean(x)          # 2.0 (훈련 데이터 x 의 평균)
x_std = torch.std(x)            # 1.0 (훈련 데이터 x 의 표준편차, n - 1 로 나눔)
x = (x - x_mean) / x_std        # [[-1.], [0.], [1.]]
##########################################################

#2. 모델 구성
model = nn.Linear(1, 1).to(DEVICE)

#3. 컴파일, 훈련
criterion = nn.MSELoss()
# optimizer = optim.SGD(model.parameters(), lr=0.01)    # 스케일링 후 lr=0.01 은 100 epoch 로 부족 (4 예측 약 3.3 ~ 3.7)
optimizer = optim.SGD(model.parameters(), lr=0.1)       # 스케일링한 데이터는 lr 을 키워도 안정적 -> 4 예측 약 4.0

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()

    hypothesis = model(x)

    loss = criterion(hypothesis, y)
    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 100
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

result = model((torch.Tensor([[4]]).to(DEVICE) - x_mean) / x_std)  # 훈련 x 와 같은 x_mean · x_std 로 스케일링 -> (4 - 2) / 1 = 2
print("4의 예측값 :", result)
print("4의 예측값 :", result.item())

# lr=0.01 (수정 전)
# 최종 loss : 0.07080154120922089
# 4의 예측값 : 3.3310022354125977

# lr=0.1 (수정 후)
# 최종 loss : 9.592326932761353e-14
# 4의 예측값 : tensor([[4.0000]], device='cuda:0', grad_fn=<AddmmBackward0>)
# 4의 예측값 : 3.999999523162842

