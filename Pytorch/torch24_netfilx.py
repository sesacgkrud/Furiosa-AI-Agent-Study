# torch23_CustomDataset5_Mnist.py 베이스 (+ torch21_LSTM1.py 의 #2부터 ~ )

# [목적] Netflix 주가 csv (train.csv) 로 Custom Dataset 을 만들어 30 일씩 묶고, LSTM 으로 다음 날 종가 (Close) 예측하기
#   torch22 · 23 의 Custom Dataset + torch21 의 LSTM 회귀를 실제 시계열 data 에 적용
#
# [새로 나온 부분]
#   1. pd.read_csv 로 train.csv (967 일, Date · Open · High · Low · Volume · Close) 읽기
#      test.csv 는 2019-10-21 ~ 2019-11-15 20 일 Date · Open · High · Low · Volume 만 있고 Close 가 없다 (읽기만 하고 쓰지 않는다)
#   2. Custom_Dataset(df, timesteps=30)
#      __init__    : x = Open · High · Low 3 column 을 MinMax scaling, y = Close (scaling 안 함)
#      __len__     : 967 - 30 = 937 개 (30 일 묶음 + 다음 날 정답이 있는 시작 위치 수)
#      __getitem__ : x[idx : idx+30] (30, 3) 와 y[idx+30] (다음 날 Close) -> 묶음을 미리 만들지 않고 꺼낼 때 자른다
#      -> DataLoader(batch_size=32) : 937 / 32 -> batch 30 개, x (32, 30, 3) · y (32,), 마지막 batch 9 개
#   3. nn.LSTM(input_size=3, hidden_size=64, batch_first=True) -> 마지막 timestep -> Linear 64 -> 16 -> 8 -> 1
#   4. 훈련 · 평가는 torch21 그대로 가져와서 수정
#      batch 를 .to(DEVICE) 로 GPU 에 보내고, y (32,) 를 reshape(-1, 1) 로 model 출력 (32, 1) 과 맞춘다
#   5. 예측 : train 마지막 30 일로 다음 날 (2019-10-21) Close 예측 (test.csv 에 Close 가 없어서 정답 비교는 못 한다)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader, Dataset
from torchvision.datasets import MNIST
import pandas as pd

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
path = "./_data/netflix/"
train_csv = pd.read_csv(path + "train.csv")
test_csv = pd.read_csv(path + "test.csv")
print(train_csv)
#            Date  Open  High  Low    Volume  Close
# 0    2015-12-16   120   123  118  13181000    123
# 1    2015-12-17   124   126  122  17284900    123
# 2    2015-12-18   121   122  118  17948100    118
# 3    2015-12-21   120   120  116  11670000    117
# 4    2015-12-22   117   117  115   9689000    116
# ..          ...   ...   ...  ...       ...    ...
# 962  2019-10-14   284   287  282   5513200    286
# 963  2019-10-15   284   286  279   7685600    284
# 964  2019-10-16   283   288  281  16175900    286
# 965  2019-10-17   304   309  288  38258900    293
# 966  2019-10-18   289   291  273  23429900    275

# [967 rows x 6 columns]

print(train_csv.info())                         # 967 행, 결측치 없음, Date 는 str · 나머지 int64
print(train_csv.describe())                     # Close min 83 · max 419 · mean 223.8

from torch.utils.data.dataset import Dataset, TensorDataset
from torch.utils.data import dataloader         # 소문자 dataloader module (쓰지 않는다, DataLoader 는 위에서 import)

class Custom_Dataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.train_csv = df

        self.x = self.train_csv.iloc[:, 1:4].to_numpy(np.float32)  # 1 ~ 3 column = Open · High · Low (Volume 은 뺐다) -> (967, 3)
        self.x = (self.x - np.min(self.x, axis=0)) / \
                 (np.max(self.x, axis=0) - np.min(self.x, axis=0))  # MinMax scaling : column 별 (axis=0) 0 ~ 1

        self.y = self.train_csv['Close'].to_numpy(np.float32)  # 정답 종가 (967,), scaling 하지 않아서 예측도 실제 가격으로 나온다
        self.timesteps = timesteps

    def __len__(self):
        return len(self.x) - self.timesteps     # 967 - 30 = 937 (+1 은 안 한다)
        # +1을 하지 않는 이유 : 마지막 시점의 다음 날을 데이터의 정답으로 사용
        # (idx 가 936 일 때 x 는 936 ~ 965, y 는 966 번째 = 마지막 날 -> 937 이면 y 가 967 번째라 없다)

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.timesteps]  # idx 가 0 이면 0 ~ 29번째 30 일 -> (30, 3)
        y = self.y[idx + self.timesteps]        # 30번째 = 30 일 다음 날의 Close
        return x, y                             # numpy 그대로 돌려준다 -> DataLoader 가 묶으면서 Tensor (cpu) 로 바꾼다

custom_dataset = Custom_Dataset(df=train_csv, timesteps=30)
train_loader = DataLoader(custom_dataset, batch_size=32, shuffle=True)  # 937 / 32 -> batch 30 개 (마지막 9 개)
for batch_idx, (xb, yb) in enumerate(train_loader):
    print("========== 배치 :", batch_idx, "==========")
    print("x :", xb.shape)
    print("y :", yb.shape)

    # ========== 배치 : 0 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 1 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 2 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 3 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 4 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 5 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 6 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 7 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 8 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 9 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 10 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 11 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 12 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 13 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 14 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 15 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 16 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 17 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 18 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 19 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 20 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 21 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 22 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 23 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 24 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 25 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 26 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 27 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 28 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ========== 배치 : 29 ==========
    # x : torch.Size([9, 30, 3])
    # y : torch.Size([9])

#2. 모델 구성
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        # model.add(LSTM(64, input_shape=(30, 3)))
        self.lstm_layer1 = nn.LSTM(
            input_size=3,                       # features : Open · High · Low
            hidden_size=64,                     # torch21 의 32 -> 64
            batch_first=True,
        )

        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)

        self.fc1 = nn.Linear(64, 16)            # 마지막 timestep 의 hidden 64 개
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.lstm_layer1(x)
        # x = x.reshape(-1, 3*32)     # (2, 3*32)
        x = x[:, -1, :]                         # (b, 30, 64) -> (b, 64)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)
model = LSTM().to(DEVICE)

from torchinfo import summary
summary(model, (10, 30, 3))                     # (batch 10, timesteps 30, features 3)
# ==========================================================================================
# Layer (type:depth-idx)                   Output Shape              Param #
# ==========================================================================================
# LSTM                                     [10, 1]                   --
# ├─LSTM: 1-1                              [10, 30, 64]              17,664
# ├─Linear: 1-2                            [10, 16]                  1,040
# ├─Linear: 1-3                            [10, 8]                   136
# ├─ReLU: 1-4                              [10, 8]                   --
# ├─Linear: 1-5                            [10, 1]                   9
# ==========================================================================================
# Total params: 18,849
# Trainable params: 18,849
# Non-trainable params: 0
# Total mult-adds (Units.MEGABYTES): 5.31
# ==========================================================================================
# Input size (MB): 0.00
# Forward/backward pass size (MB): 0.16
# Params size (MB): 0.08
# Estimated Total Size (MB): 0.23
# ==========================================================================================
#   LSTM parameter : 4 * (3 * 64 + 64 * 64 + 64 + 64) = 17,664 (gate 4 개)
#   fc1 parameter : 64 * 16 + 16 = 1,040

#3. 컴파일, 훈련
from sklearn.metrics import r2_score

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)            # Dataset 이 numpy 를 돌려줘서 batch 가 cpu 에 있다 -> model 과 같은 GPU 로
        y_batch = y_batch.to(DEVICE).reshape(-1, 1)  # (32,) -> (32, 1) : model 출력 (32, 1) 과 모양을 맞춘다
        # 안 맞추면 MSELoss 가 (32, 1) 과 (32,) 를 broadcast 해서 (32, 32) 로 비교 -> loss 가 틀리게 나온다 (UserWarning)

        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)

epochs = 500
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    if epoch % 50 == 0:
        print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()

    total_loss = 0

    y_predict = []
    y_true = []

    with torch.no_grad():
        for x_batch, y_batch in loader:
            x_batch = x_batch.to(DEVICE)
            y_batch = y_batch.to(DEVICE).reshape(-1, 1)

            y_pred = model(x_batch)

            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_true.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_true = torch.cat(y_true, dim=0)

    return total_loss / len(loader), y_predict, y_true

last_loss, y_predict, y_true = evaluate(model, criterion, train_loader)
print('최종 Loss: ', last_loss)  # MSE (가격 단위 제곱), test.csv 에 Close 가 없어서 train_loader 로 평가

r2 = r2_score(y_true.cpu().numpy(), y_predict.cpu().numpy())
print("r2 :", r2)

# train 마지막 30 일 (2019-09-09 ~ 2019-10-18, MinMax 된 Open · High · Low) 로 다음 날 (2019-10-21) Close 예측
x_predict = custom_dataset.x[-30:].reshape(1, 30, 3)  # (30, 3) -> (1, timesteps, features)
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

with torch.no_grad():
    result = model(x_predict)                   # (1, 1)
print('2019-10-21 Close 예측값 :', result.item())
# epoch: 500, loss: 37.8793880144755
# 최종 Loss:  30.699465974171957
# r2 : 0.9970946311950684
# 2019-10-21 Close 예측값 : 283.9808349609375
#   loss 는 y (Close 83 ~ 419) 를 scaling 하지 않은 MSE 라 크게 나온다 (최종 Loss 30.7 -> RMSE 약 5.5 달러 차이)
#   GPU 에서 500 epoch 실행 시간은 30 초 ~ 1 분 40 초 정도 (실행할 때마다 다르다)
