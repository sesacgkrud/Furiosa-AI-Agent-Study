# torch16_1_mnist.py 베이스

# [목적] .data / 255. · reshape 대신 torchvision transforms 로 MNIST 전처리하기
#
# [torch16_1_mnist.py 에서 바뀐 부분]
#   1. transf = Compose([ToTensor(), Lambda(lambda x : x.view(-1))]) 를 만들어 MNIST(..., transform=transf) 로 넘긴다
#      ToTensor : (28, 28) uint8 0 ~ 255 -> (1, 28, 28) float32 0 ~ 1 / Lambda : (784,) 로 펴기
#   2. data 를 꺼낼 때마다 변환하므로 .data · .targets · TensorDataset 없이 MNIST Dataset 을 바로 DataLoader 에 넣는다
#   3. data 확인 print 는 지웠다
#   model · 훈련 · 평가 코드는 그대로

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
from torchvision.transforms import Compose, ToTensor, Lambda
transf = Compose([                              # Compose : 여러 변환을 순서대로 묶는다
    ToTensor(),
    Lambda(lambda x : x.view(-1))               # (1, 28, 28) -> (784,) 한 줄로 펴기 (16_1 의 reshape(-1, 784) 역할)
])
# ToTensor() : PIL image -> Tensor
#   - image 형태 : (28, 28) -> (1, 28, 28) (channel, 세로, 가로)
#   - 자료형 : uint8 -> float32
#   - pixel 범위 : 0 ~ 255 -> 0 ~ 1 (16_1 의 /255. 역할)

path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True, transform=transf)  # transform : 꺼낼 때마다 image 1 장씩 변환
test_dataset = MNIST(path, train = False, download = True, transform=transf)

# batch 정의 : MNIST 는 (x, y) 를 함께 돌려줘서 TensorDataset 없이 바로 DataLoader 에 넣는다
train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True,)
test_loader = DataLoader(test_dataset, batch_size = 32, shuffle = False,)

#2. 모델 구성
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU()
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU()
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU()
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU()
        )
        self.hidden_layer5 = nn.Sequential(
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.output_layer = nn.Linear(32, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = DNN(784).to(DEVICE)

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

# epoch: 10, loss: 0.1137, acc:0.967, val_loss: 0.1375, val_acc: 0.958
# 최종 Loss : 0.1374906473525297
# 최종 Acc : tensor(0.9584, device='cuda:0')
# torch16_1 과 결과가 완전히 같다 (ToTensor 의 0 ~ 1 변환 = .data/255., Lambda 펴기 = reshape)