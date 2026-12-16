# torch16_3_mnist_dropout.py 베이스 (+ FashionMNIST data)

# [목적] 같은 DNN (Dropout) 을 FashionMNIST 에 쓰기
#   x : 28 x 28 흑백 image / y : 티셔츠 · 바지 · 신발 등 10 class, train 60000 장 / test 10000 장
#
# [torch16_3_mnist_dropout.py 에서 바뀐 부분]
#   1. MNIST -> FashionMNIST, path 는 ./_data/torch/fashion/
#   2. DNN(784) -> DNN(28*28) (같은 값)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST, FashionMNIST  # FashionMNIST : 옷 · 신발 · 가방 10 종류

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

path = './_data/torch/fashion/'                 # fashion/ 폴더에 따로 받는다
train_dataset = FashionMNIST(path, train = True, download = True, transform=transf)
test_dataset = FashionMNIST(path, train = False, download = True, transform=transf)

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

model = DNN(28*28).to(DEVICE)                   # 28 * 28 = 784 (MNIST 와 같은 크기)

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

# epoch: 10, loss: 0.4079, acc:0.856, val_loss: 0.4075, val_acc: 0.853
# 최종 Loss : 0.40754189542212044
# 최종 Acc : tensor(0.8532, device='cuda:0')
# 처음에 적어 둔 결과와 같다, MNIST (0.964) 보다 어려운 data 라 acc 가 낮다