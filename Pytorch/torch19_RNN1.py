# torch18_summary.py 베이스 (+ keras54_RNN1.py data)

# [목적] keras SimpleRNN 으로 했던 시계열 예제 (1 ~ 10) 를 PyTorch nn.RNN 으로 만들고 torchinfo summary 로 확인하기
#   x : [1,2,3] ~ [7,8,9] 3 개씩 묶은 7 개 / y : 바로 다음 값 4 ~ 10
#
# [새로 나온 부분]
#   1. x.reshape(7, 3, 1) : RNN 입력은 (N, timesteps, features) 3 차원
#   2. Tensor 로 바꾼 x · y 를 TensorDataset · DataLoader(batch_size=2, shuffle=True) 로 나누고 iter · next 로 첫 batch 확인
#   3. nn.RNN(input_size=1, hidden_size=32, batch_first=True)
#      model 에 넣으면 (출력, 마지막 hidden state) 2 개를 돌려준다 -> x, _ = self.rnn_layer1(x)
#      출력 (batch, timesteps, hidden) = (2, 3, 32) 를 reshape(-1, 3*32) 로 펴서 Linear 96 -> 16 -> 8 -> 1
#   4. summary(model, (2, 3, 1)) 로 층별 출력 모양 · parameter 확인 (훈련 코드는 없다)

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
datasets = np.array([1,2,3,4,5,6,7,8,9,10])     # 원본 시계열 (x, y 로 자르기 전)

# 한 칸씩 밀면서 3개 묶음을 만든다 -> 마지막 묶음이 [7,8,9] 라 7줄이 나온다
x = np.array([[1,2,3],
              [2,3,4],
              [3,4,5],
              [4,5,6],
              [5,6,7],
              [6,7,8],
              [7,8,9],
              ])

y = np.array([4,5,6,7,8,9,10])                  # 각 묶음의 '다음 값' 이 정답이다

print(x.shape, y.shape)                         # (7, 3) (7,)

x = x.reshape(x.shape[0], x.shape[1], 1)        # 2차원에서 3차원으로 변환
print(x.shape)                                  # (7, 3, 1) -> (N, timesteps, features)

# 1) numpy -> torch Tensor
x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)  # (7,) -> (7, 1)
print(x.shape)                                  # torch.Size([7, 3, 1])

# 2) x 와 y 를 합친다
from torch.utils.data import TensorDataset, DataLoader
train_set = TensorDataset(x, y)

# 3) batch 를 정의한다
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)  # 7 개 -> batch 4 개 (2, 2, 2, 1)

aaa = iter(train_loader)
bbb = next(aaa)                                 # 첫 batch 하나 꺼내기 (Day72 iter · next)
print(bbb)                                      # 첫 batch : [x (2, 3, 1), y (2, 1)], shuffle=True 라 [5,6,7] · [6,7,8] 이 나왔다
# [tensor([[[5.],
#          [6.],
#          [7.]],
#
#         [[6.],
#          [7.],
#          [8.]]], device='cuda:0'), tensor([[8.],
#         [9.]], device='cuda:0')]

#2. 모델 구성
class RNN(nn.Module):
    def __init__(self):
        super().__init__()

        # model.add(SimpleRNN(32, input_shape=(3,1)))
        # SimpleRNN(units, input_shape=(timesteps, input_dim))
        self.rnn_layer1 = nn.RNN(               # nn.RNN = keras SimpleRNN
            input_size=1,                       # features 1 개 (keras input_dim)
            hidden_size=32,                     # 출력 node 수 = keras SimpleRNN 의 units
            batch_first=True,                   # 입력 · 출력을 (batch, timesteps, features) 순서로
        )
        self.fc1 = nn.Linear(3*32, 16)          # 3 timestep * hidden 32 = 96
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.rnn_layer1(x)              # 출력 (batch, timesteps, hidden) = (2, 3, 32), _ 는 마지막 hidden state
        x = x.reshape(-1, 3*32)                 # 3 timestep 출력을 모두 펴서 (2, 96)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)
model = RNN().to(DEVICE)

from torchinfo import summary
summary(model, (2, 3, 1))                       # (batch 2, timesteps 3, features 1)
# ==========================================================================================
# Layer (type:depth-idx)                   Output Shape              Param #
# ==========================================================================================
# RNN                                      [2, 1]                    --
# ├─RNN: 1-1                               [2, 3, 32]                1,120
# ├─Linear: 1-2                            [2, 16]                   1,552
# ├─Linear: 1-3                            [2, 8]                    136
# ├─ReLU: 1-4                              [2, 8]                    --
# ├─Linear: 1-5                            [2, 1]                    9
# ==========================================================================================
# Total params: 2,817
# Trainable params: 2,817
# Non-trainable params: 0
# Total mult-adds (Units.MEGABYTES): 0.01
# ==========================================================================================
# Input size (MB): 0.00
# Forward/backward pass size (MB): 0.00
# Params size (MB): 0.01
# Estimated Total Size (MB): 0.01
# ==========================================================================================

#   RNN parameter : 1 * 32 + 32 * 32 + 32 + 32 = 1,120 (입력 weight + hidden weight + bias 2 개)
#   fc1 parameter : 96 * 16 + 16 = 1,552
