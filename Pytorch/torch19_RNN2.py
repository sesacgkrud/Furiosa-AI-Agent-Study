# torch19_RNN1.py 베이스

# [목적] RNN 출력 중 마지막 timestep 만 써서 Linear 에 넣고, 훈련 · 평가 · [7, 8, 9] 다음 값 예측까지 하기
#
# [torch19_RNN1.py 에서 바뀐 부분]
#   1. batch_first=True 설명 추가 (False 가 default -> (timesteps, batch, input_dim))
#   2. forward 에서 reshape(-1, 3*32) 대신 x[:, -1, :] : (2, 3, 32) -> (2, 32) 마지막 timestep 만 사용
#      -> fc1 입력을 3*32 에서 32 로 바꿔야 한다 (안 바꾸면 mat1 and mat2 shapes cannot be multiplied 에러)
#   3. 훈련 : nn.MSELoss · Adam(lr=0.001) · 500 epoch, train 함수는 Day72 와 같은 batch 반복
#   4. 평가 : evaluate 에서 batch 별 예측 · 정답을 모아 torch.cat, r2_score (data 가 7 개라 train_loader 로 평가)
#   5. 예측 : [7, 8, 9] 를 (1, 3, 1) 로 바꿔 no_grad 로 다음 값 예측 (정답 10)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST

# import warnings
# warnings.filterwarnings('ignore')

########## 랜덤 고정 ##########
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##############################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device('cuda' if USE_CUDA else 'cpu')
print('torch', torch.__version__, '사용 device:', DEVICE)

#1. 데이터
datasets = np.array([1,2,3,4,5,6,7,8,9,10])

x = np.array([[1,2,3],
              [2,3,4],
              [3,4,5],
              [4,5,6],
              [5,6,7],
              [6,7,8],
              [7,8,9],
              ])

y = np.array([4,5,6,7,8,9,10])

print(x.shape, y.shape)

x = x.reshape(x.shape[0], x.shape[1], 1)
print(x.shape)

# 1) numpy -> torch Tensor
x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)
print(x.shape)

# 2) x 와 y 를 합친다
from torch.utils.data import TensorDataset, DataLoader
train_set = TensorDataset(x, y)

# 3) batch 를 정의한다
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)

aaa = iter(train_loader)
bbb = next(aaa)
print(bbb)


#2. 모델 구성
class RNN(nn.Module):
    def __init__(self):
        super().__init__()

        # model.add(SimpleRNN(32, input_shape=(3,1)))
        self.rnn_layer1 = nn.RNN(
            input_size=1,
            hidden_size=32,
            batch_first=True,                   # 항상 넣어주기 (default 는 False)
            # True : (batch, timesteps, input_dim)
            # False : (timesteps, batch, input_dim) -> default
        )

        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)

        # 에러 : mat1 and mat2 shapes cannot be multiplied (2x32 and 96x16)
        # 원인 : forward 를 reshape(-1, 3*32) -> x[:, -1, :] 로 바꿔서 fc1 입력이 96 -> 32 로 줄었는데
        #        fc1 의 입력 크기는 3*32(=96) 그대로였다
        # 수정 : nn.Linear(3*32, 16) -> nn.Linear(32, 16)
        self.fc1 = nn.Linear(32, 16)            # 마지막 timestep 의 hidden 32 개만 입력
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.rnn_layer1(x)              # "_" : 마지막 hidden state (쓰지 않아서 _ 로 받는다)
        # x = x.reshape(-1, 3*32)     # (2, 3*32)
        x = x[:, -1, :]                         # (2, 3, 32) -> (2, 32) 마지막 timestep 만 사용
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)
model = RNN().to(DEVICE)

from torchinfo import summary
summary(model, (2, 3, 1))
# ==========================================================================================
# Layer (type:depth-idx)                   Output Shape              Param #
# ==========================================================================================
# RNN                                      [2, 1]                    --
# ├─RNN: 1-1                               [2, 3, 32]                1,120
# ├─Linear: 1-2                            [2, 16]                   528
# ├─Linear: 1-3                            [2, 8]                    136
# ├─ReLU: 1-4                              [2, 8]                    --
# ├─Linear: 1-5                            [2, 1]                    9
# ==========================================================================================
# Total params: 1,793
# Trainable params: 1,793
# Non-trainable params: 0
# Total mult-adds (Units.MEGABYTES): 0.01
# ==========================================================================================
# Input size (MB): 0.00
# Forward/backward pass size (MB): 0.00
# Params size (MB): 0.01
# Estimated Total Size (MB): 0.01
# ==========================================================================================

#3. 컴파일, 훈련
from sklearn.metrics import r2_score

criterion = nn.MSELoss()                        # 회귀
optimizer = optim.Adam(model.parameters(), lr=0.001)  # torch19 는 lr 0.001

def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
        optimizer.zero_grad()
        hypothesis = model(x_batch)             # (2, 3, 1) -> (2, 1)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

epochs = 500
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    if epoch % 50 == 0:                         # 50 epoch 마다 출력
        print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()

    total_loss = 0

    y_predict = []
    y_true = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)

            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_true.append(y_batch)              # shuffle=True 라 정답도 같은 순서로 모아야 한다

    y_predict = torch.cat(y_predict, dim=0)     # (7, 1)
    y_true = torch.cat(y_true, dim=0)           # (7, 1)

    return total_loss / len(loader), y_predict, y_true

last_loss, y_predict, y_true = evaluate(model, criterion, train_loader)  # test 없이 train_loader 로 평가
print('최종 Loss: ', last_loss)

r2 = r2_score(y_true.cpu().numpy(), y_predict.cpu().numpy())
print("r2 :", r2)                               # 데이터가 7개뿐이라 훈련 데이터로 평가한 값이다

# [7, 8, 9] 다음 값인 10 을 예측한다
x_predict = np.array([7,8,9]).reshape(1, 3, 1)  # (3,) -> (N, timesteps, features)
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

with torch.no_grad():
    result = model(x_predict)                   # (1, 1)
print('[7, 8, 9] 의 예측값 :', result.item())
# 최종 Loss:  0.0008628646901343018
# r2 : 0.999765932559967
# [7, 8, 9] 의 예측값 : 9.940287590026855

#   epoch: 500, loss: 0.003461688274910557
#   마지막 timestep 만 써서 Linear 가 작아져 parameter 가 2,817 -> 1,793 으로 줄었다
#   SEED = 333 이라 다시 실행해도 같은 값
