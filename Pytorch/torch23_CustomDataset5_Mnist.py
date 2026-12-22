# torch16_1_mnist.py 베이스 (+ torch22_CustomDataset4.py 의 Custom Dataset, torch17_cnn01_mnist.py 의 CNN)

# [목적] MNIST 를 TensorDataset 대신 직접 만든 CustomDataset 으로 합치고, DNN 대신 CNN 으로 분류하기
#
# [torch16_1_mnist.py 에서 바뀐 부분]
#   1. MNIST 구조를 print 로 보던 부분과 reshape(-1, 784) 로 펴는 부분은 뺐다
#   2. TensorDataset 은 주석 처리하고 CustomDataset(Dataset) 으로 x · y 를 합친다
#      __init__    : x.unsqueeze(1) 로 (N, 28, 28) -> (N, 1, 28, 28) channel 차원 추가, y.long()
#      __len__     : 60000 / 10000
#      __getitem__ : (x (1, 28, 28), y) 샘플 하나 -> DataLoader 가 32 개씩 묶어 (32, 1, 28, 28)
#   3. class DNN -> class CNN : torch17_cnn01 과 같은 Conv2d · ReLU · MaxPool2d · Dropout 3 블록 + Linear 32 -> 16 -> 10
#      torch17 은 Resize(56) 으로 56 x 56 이었지만 여기는 .data 그대로 28 x 28 이라 마지막이 (16, 1, 1) -> Linear(16*1*1, 32)
#   4. model = CNN(1)
#   훈련 · 평가 코드는 그대로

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
path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True)
test_dataset = MNIST(path, train = False, download = True)

x_train, y_train = train_dataset.data/255., train_dataset.targets
x_test, y_test = test_dataset.data/255., test_dataset.targets

# 1) x 와 y 를 합친다
# train_dset = TensorDataset(x_train, y_train)
# test_dset = TensorDataset(x_test, y_test)

# TensorDataset 대신 CustomDataset 으로 합친다 (torch22_CustomDataset4 방식)
class CustomDataset(Dataset):
    def __init__(self, x, y):
        self.x = x.unsqueeze(1)                 # (N, 28, 28) -> (N, 1, 28, 28) channel 차원 추가 (CNN 입력)
        self.y = y.long()                       # 다중분류 -> CrossEntropyLoss 정답은 long (targets 는 이미 int64)

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        return self.x[index], self.y[index]     # 개별 샘플 (x (1, 28, 28), y) 반환

train_dset = CustomDataset(x_train, y_train)
test_dset = CustomDataset(x_test, y_test)
print(len(train_dset), len(test_dset))          # 60000 10000
print(train_dset[0][0].shape, train_dset[0][1]) # torch.Size([1, 28, 28]) tensor(5)


# 2) batch 를 정의한다
train_loader = DataLoader(train_dset, batch_size = 32, shuffle = True,)
test_loader = DataLoader(test_dset, batch_size = 32, shuffle = False,)


#2. 모델 구성
class CNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(CNN, self).__init__()

        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),  # (b, 1, 28, 28) -> (b, 64, 26, 26)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),  # (b, 64, 13, 13)
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size = (3, 3), stride = 1),  # (b, 64, 13, 13) -> (b, 32, 11, 11)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2)),  # (b, 32, 5, 5) : 11 // 2 = 5
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size = (3, 3), stride = 1),  # (b, 32, 5, 5) -> (b, 16, 3, 3)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2,2)),  # (b, 16, 1, 1) : 3 // 2 = 1
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*1*1, 32),              # torch17 은 56 x 56 이라 16*5*5, 여기는 28 x 28 이라 16*1*1 = 16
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
        x = x.view(x.shape[0], -1)              # Flatten : (b, 16, 1, 1) -> (b, 16)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)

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

# epoch: 10, loss: 0.4088, acc:0.875, val_loss: 0.1628, val_acc: 0.952
# ==========================================
# 최종 Loss : 0.16277991416313634
# 최종 Acc : tensor(0.9523, device='cuda:0')
# 같은 CustomDataset 으로 DNN 은 val_acc 0.958, torch17_cnn01 (56 x 56) 은 0.986
# 28 x 28 에 MaxPool 3 번이라 마지막이 (16, 1, 1) 로 작아져 Linear 에 16 개만 들어간다 -> DNN 보다 낮게 나왔다
# 같은 코드를 다시 실행하면 val_acc 0.950 (최종 Acc 0.9501) -> SEED 를 고정해도 GPU (cuDNN) Conv 연산은 실행마다 소수점이 조금 달라진다
