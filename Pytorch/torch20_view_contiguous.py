# torch19_RNN2.py 베이스

# [목적] RNN 출력을 펼 때 reshape · view · contiguous 차이 확인하기
#
# [torch19_RNN2.py 에서 바뀐 부분]
#   1. forward 에서 x[:, -1, :] 는 주석 처리하고, 다시 3 timestep 을 모두 펴서 쓴다 -> fc1 = nn.Linear(3*32, 16)
#   2. 펴는 방법 3 가지 비교
#      (1) x.reshape(-1, 3*32)              : 잘 된다
#      (2) x.view(-1, 3*32)                 : RuntimeError (view size is not compatible with input tensor's size and stride)
#      (3) x.contiguous() -> x.view(-1, 3*32) : 잘 된다 (코드는 이 방법)
#   batch_first=True 인 nn.RNN 출력은 memory 상 (timesteps, batch, hidden) 순서를 뒤집어 보여주는 것이라 연속이 아니다
#   -> view 는 memory 를 그대로 다시 읽는 것이라 안 되고, reshape · contiguous 는 필요하면 복사해서 연속으로 만든다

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
            batch_first=True,
        )

        # self.rnn_layer1 = nn.RNN(1, 32, batch_first=True)

        self.fc1 = nn.Linear(3*32, 16)          # 3 timestep 을 모두 펴서 입력 96 (torch19_RNN1 과 같다)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.rnn_layer1(x)

        # (1) reshape : 잘 돌아간다 (memory 가 연속이 아니면 알아서 복사해서 바꾼다)
        # x = x.reshape(-1, 3*32)     # (2, 3*32)

        # (2) view : Error (view 는 memory 가 연속인 Tensor 에만 쓸 수 있다)
        # x = x.view(-1, 3*32)
        # RuntimeError:
        # view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces).
        # Use .reshape(...) instead.

        # (3) view 를 꼭 쓰고 싶으면 .contiguous() 로 memory 를 연속으로 만든 다음 view
        x = x.contiguous()                      # 연속인 memory 로 복사한 Tensor 를 돌려준다 (이미 연속이면 그대로)
        x = x.view(-1, 3*32)                    # (2, 3, 32) -> (2, 96)

        # x = x[:, -1, :]             # (2, 3, 32) -> (2, 32) 마지막 timestep 만 사용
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
# 최종 Loss:  0.00041026707913260907
# r2 : 0.9999015927314758
# [7, 8, 9] 의 예측값 : 9.972517967224121

#   epoch: 500, loss: 0.0005992330479784869
#   summary 의 Linear 1-2 · Total params 는 torch19_RNN2 결과 (528 · 1,793) 를 그대로 적어 둔 것이라
#   실행 결과 (fc1 96 * 16 + 16 = 1,552 · 2,817) 로 고쳤다
