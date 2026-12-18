# torch19_RNN2.py 베이스
#   (처음 메모는 "torch19_RNN1.py 베이스" 였지만 x[:, -1, :] · 훈련 · 예측 코드까지 들어 있어서 torch19_RNN2 와 같은 코드)

# [목적] nn.RNN 대신 nn.LSTM 으로 같은 시계열 예측하기 (keras LSTM 과 같은 구조)
#
# [torch19_RNN2.py 에서 바뀐 부분]
#   1. class RNN -> class LSTM, self.rnn_layer1 = nn.RNN(...) -> self.lstm_layer1 = nn.LSTM(...) (인자 그대로)
#   2. forward 의 x, _ = self.lstm_layer1(x) : "_" 가 (h_n, c_n) 2 개 (RNN 은 h_n 1 개)
#   3. model = LSTM().to(DEVICE)
#   LSTM 은 gate 4 개 (input · forget · cell · output) 라 parameter 가 RNN 의 4 배 (1,120 -> 4,480)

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
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        # model.add(SimpleRNN(32, input_shape=(3,1)))
        self.lstm_layer1 = nn.LSTM(             # nn.LSTM = keras LSTM, 인자는 nn.RNN 과 같다
            input_size=1,
            hidden_size=32,
            batch_first=True,
        )

        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)

        self.fc1 = nn.Linear(32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.lstm_layer1(x)             # "_" = (h_n, c_n) : LSTM 은 hidden state 와 cell state 2 개를 돌려준다
        # x = x.reshape(-1, 3*32)     # (2, 3*32)
        x = x[:, -1, :]                         # (2, 3, 32) -> (2, 32) 마지막 timestep 만 사용
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)
model = LSTM().to(DEVICE)

from torchinfo import summary
summary(model, (2, 3, 1))
# ==========================================================================================
# Layer (type:depth-idx)                   Output Shape              Param #
# ==========================================================================================
# LSTM                                     [2, 1]                    --
# ├─LSTM: 1-1                              [2, 3, 32]                4,480
# ├─Linear: 1-2                            [2, 16]                   528
# ├─Linear: 1-3                            [2, 8]                    136
# ├─ReLU: 1-4                              [2, 8]                    --
# ├─Linear: 1-5                            [2, 1]                    9
# ==========================================================================================
# Total params: 5,153
# Trainable params: 5,153
# Non-trainable params: 0
# Total mult-adds (Units.MEGABYTES): 0.03
# ==========================================================================================
# Input size (MB): 0.00
# Forward/backward pass size (MB): 0.00
# Params size (MB): 0.02
# Estimated Total Size (MB): 0.02
# ==========================================================================================

#3. 컴파일, 훈련
from sklearn.metrics import r2_score

criterion = nn.MSELoss()
optimizer = optim.Adam(model.parameters(), lr=0.001)

def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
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
            y_pred = model(x_batch)

            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_true.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)
    y_true = torch.cat(y_true, dim=0)

    return total_loss / len(loader), y_predict, y_true

last_loss, y_predict, y_true = evaluate(model, criterion, train_loader)
print('최종 Loss: ', last_loss)

r2 = r2_score(y_true.cpu().numpy(), y_predict.cpu().numpy())
print("r2 :", r2)

x_predict = np.array([7,8,9]).reshape(1, 3, 1)
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

with torch.no_grad():
    result = model(x_predict)
print('[7, 8, 9] 의 예측값 :', result.item())
# 최종 Loss:  0.00014528062365570804
# r2 : 0.9999600648880005
# [7, 8, 9] 의 예측값 : 9.99279499053955

#   epoch: 500, loss: 0.00016032161693146918
#   summary 주석은 torch19_RNN2 결과 (RNN · 1,120 · 1,793) 를 그대로 적어 둔 것이라 실행 결과 (LSTM · 4,480 · 5,153) 로 고쳤다
#   torch19_RNN2 (r2 0.99977, 예측 9.940) 보다 loss 가 작고 10 에 더 가깝다
