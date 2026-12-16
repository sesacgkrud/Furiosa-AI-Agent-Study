# torch17_cnn02_flatten.py 베이스

# [목적] torchinfo 의 summary 로 PyTorch model 의 층별 출력 모양 · parameter 수 확인하기 (keras model.summary() 처럼)
#
# [torch17_cnn02_flatten.py 에서 바뀐 부분]
#   1. model.summary() 는 nn.Module 에 없어서 주석 처리, print(model) 도 주석 처리
#   2. from torchinfo import summary -> summary(model, (32, 1, 56, 56)) : batch 32, 흑백 1 channel, 56 x 56 입력으로 확인
#   3. summary 뒤에 exit() 로 종료 -> 훈련 · 평가 코드는 그대로 두었지만 실행되지 않는다
#   model 구조는 torch17_cnn02 와 같다 (전체 parameter 37,258 개)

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
from torchvision.transforms import Compose, ToTensor, Lambda, Resize
transf = Compose([
    Resize(56),
    ToTensor(),
    # Lambda(lambda x : x.view(-1))   # cnn 할것이기 때문에 지움
])

path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True, transform=transf)
test_dataset = MNIST(path, train = False, download = True, transform=transf)

# batch 정의
train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True,)
test_loader = DataLoader(test_dataset, batch_size = 32, shuffle = False,)

#2. 모델 구성
class CNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(CNN, self).__init__()

        # model.add(Conv2D(64, (3,3), input_shape = (56, 56, 1)))
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),  # parameter 1 * 64 * 3 * 3 + 64 = 640 (입력 channel * filter 수 * kernel + bias)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size = (3, 3), stride = 1),  # parameter 64 * 32 * 3 * 3 + 32 = 18464
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2)),
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size = (3, 3), stride = 1),  # parameter 32 * 16 * 3 * 3 + 16 = 4624
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2,2)),
            nn.Dropout(p= 0.2)

        )

        self.flatten = nn.Flatten()


        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*5*5, 32),              # parameter 400 * 32 + 32 = 12832
            nn.ReLU(),
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(32, 16),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(16, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        # x = x.view(x.shape[0], -1)   # flatten
        x = self.flatten(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)

# model.summary()   # keras 와 달리 nn.Module 에는 summary() 메서드가 없다 -> AttributeError
# print(model)      # 층 구성만 출력 (출력 모양 · parameter 수는 안 나온다)

print("#############################################")
# pip install torchinfo   (torchinfo 1.8.0)
from torchinfo import summary
summary(model, (32, 1, 56, 56))                 # input_size = (batch, channel, 세로, 가로) 를 넣으면 실제로 forward 를 한 번 돌려서 층별 출력 모양 · parameter 수를 보여준다
# exit()                                        # summary 만 보고 여기서 종료 -> 아래 훈련 · 평가 코드는 실행되지 않는다

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 1e-4)

def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

        optimizer.zero_grad()

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()

        y_predict = torch.argmax(hypothesis, 1)
        acc = (y_predict == y_batch).float().mean()

        epoch_loss += loss.item()
        epoch_acc += acc

    return epoch_loss / len(loader), epoch_acc / len(loader)

def evaluate(model, criterion, loader):
    model.eval()
    epoch_loss = 0
    epoch_acc = 0

    with torch.no_grad():
        for x_batch, y_batch in loader:
                x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)

                hypothesis = model(x_batch)
                loss = criterion(hypothesis, y_batch)

                y_predict = torch.argmax(hypothesis, 1)
                acc = (y_predict == y_batch).float().mean()

                epoch_loss += loss.item()
                epoch_acc += acc

    return epoch_loss / len(loader), epoch_acc / len(loader)

EPOCH = 10
for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss: {loss:.4f}, acc:{ acc:.3f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.3f}')

#4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)
print("==========================================")
print("최종 Loss :", loss)
print("최종 Acc :", acc)

# torch 2.15.0+cu132 사용 device: cuda
# #############################################
# ==========================================================================================
# Layer (type:depth-idx)                   Output Shape              Param #
# ==========================================================================================
# CNN                                      [32, 10]                  --
# ├─Sequential: 1-1                        [32, 64, 27, 27]          --
# │    └─Conv2d: 2-1                       [32, 64, 54, 54]          640
# │    └─ReLU: 2-2                         [32, 64, 54, 54]          --
# │    └─MaxPool2d: 2-3                    [32, 64, 27, 27]          --
# │    └─Dropout: 2-4                      [32, 64, 27, 27]          --
# ├─Sequential: 1-2                        [32, 32, 12, 12]          --
# │    └─Conv2d: 2-5                       [32, 32, 25, 25]          18,464
# │    └─ReLU: 2-6                         [32, 32, 25, 25]          --
# │    └─MaxPool2d: 2-7                    [32, 32, 12, 12]          --
# │    └─Dropout: 2-8                      [32, 32, 12, 12]          --
# ├─Sequential: 1-3                        [32, 16, 5, 5]            --
# │    └─Conv2d: 2-9                       [32, 16, 10, 10]          4,624
# │    └─ReLU: 2-10                        [32, 16, 10, 10]          --
# │    └─MaxPool2d: 2-11                   [32, 16, 5, 5]            --
# │    └─Dropout: 2-12                     [32, 16, 5, 5]            --
# ├─Flatten: 1-4                           [32, 400]                 --
# ├─Sequential: 1-5                        [32, 32]                  --
# │    └─Linear: 2-13                      [32, 32]                  12,832
# │    └─ReLU: 2-14                        [32, 32]                  --
# │    └─Dropout: 2-15                     [32, 32]                  --
# ├─Sequential: 1-6                        [32, 16]                  --
# │    └─Linear: 2-16                      [32, 16]                  528
# │    └─ReLU: 2-17                        [32, 16]                  --
# ├─Linear: 1-7                            [32, 10]                  170
# ==========================================================================================
# Total params: 37,258
# Trainable params: 37,258
# Non-trainable params: 0
# Total mult-adds (Units.MEGABYTES): 444.23
# ==========================================================================================
# Input size (MB): 0.40
# Forward/backward pass size (MB): 53.32
# Params size (MB): 0.15
# Estimated Total Size (MB): 53.87
# ==========================================================================================
#   Output Shape 이 torch17_cnn01 주석에 적은 층별 모양 (b, 64, 27, 27) -> ... -> (b, 400) 과 같다 (b = 32)
#   ReLU · MaxPool2d · Dropout · Flatten 은 가중치가 없어서 Param # 가 -- (keras summary 의 0 과 같다)
#   exit() 에서 끝나서 훈련 결과는 없다