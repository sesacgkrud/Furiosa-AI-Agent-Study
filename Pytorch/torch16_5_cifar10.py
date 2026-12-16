# torch16_4_fashion.py 베이스 (+ CIFAR10 data)

# [목적] 같은 DNN (Dropout) 을 color image CIFAR10 에 쓰기
#   x : 32 x 32 color (3 channel) image / y : 10 class, train 50000 장 / test 10000 장
#
# [torch16_4_fashion.py 에서 바뀐 부분]
#   1. FashionMNIST -> CIFAR10, path 는 ./_data/torch/cifar10/
#   2. DNN(28*28) -> DNN(32*32*3) : 한 줄로 편 입력이 3072 개

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST, FashionMNIST, CIFAR10  # CIFAR10 : 비행기 · 자동차 · 새 등 10 종류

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
transf = Compose([
    ToTensor(),
    Lambda(lambda x : x.view(-1))
])
# CIFAR10 color image : (32, 32, 3) -> ToTensor -> (3, 32, 32) -> Lambda -> (3072,)

path = './_data/torch/cifar10/'
train_dataset = CIFAR10(path, train = True, download = True, transform=transf)
test_dataset = CIFAR10(path, train = False, download = True, transform=transf)

# batch 정의
train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True,)
test_loader = DataLoader(test_dataset, batch_size = 32, shuffle = False,)

#2. 모델 구성
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU(),
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Linear(128, 128),
            nn.ReLU(),
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer3 = nn.Sequential(
            nn.Linear(128, 64),
            nn.ReLU(),
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(64, 64),
            nn.ReLU(),
            nn.Dropout(p= 0.2)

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

model = DNN(32*32*3).to(DEVICE)                 # 입력 32 * 32 * 3 = 3072 (color 3 channel)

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

# epoch: 10, loss: 1.7220, acc:0.376, val_loss: 1.6417, val_acc: 0.412
# 최종 Loss : 1.6417160632130436
# 최종 Acc : tensor(0.4120, device='cuda:0')
# 처음에 적어 둔 결과와 같다
# image 를 한 줄로 펴서 DNN 에 넣으면 위치 정보가 사라져 color image 는 acc 가 낮다 -> torch17 CNN