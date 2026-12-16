# torch17_cnn01_mnist.py 베이스

# [목적] forward 의 x.view(x.shape[0], -1) 대신 nn.Flatten() 층으로 펴기
#
# [torch17_cnn01_mnist.py 에서 바뀐 부분]
#   1. __init__ 에 self.flatten = nn.Flatten() 추가
#   2. forward 의 x = x.view(x.shape[0], -1) 는 주석 처리하고 x = self.flatten(x) 로 바꾼다
#   결과 모양 (b, 400) 은 같고 Flatten 은 가중치가 없어서 model 은 torch17_cnn01 과 같다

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
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size = (3, 3), stride = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2)),
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size = (3, 3), stride = 1),
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2,2)),
            nn.Dropout(p= 0.2)

        )

        self.flatten = nn.Flatten()    # nn.Flatten() : batch 차원만 남기고 펴기 = x.view(x.shape[0], -1), keras Flatten() 과 같다


        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*5*5, 32),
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
        # x = x.view(x.shape[0], -1)    # flatten
        x = self.flatten(x)             # (b, 16, 5, 5) -> (b, 400)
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

# epoch: 10, loss: 0.1185, acc:0.964, val_loss: 0.0501, val_acc: 0.983
# 최종 Loss : 0.05011732331841833
# 최종 Acc : tensor(0.9832, device='cuda:0')
# torch17_cnn01 (0.9859 / 다시 실행 0.9836) 과 소수점만 다르다 -> 같은 model, GPU Conv 연산이 실행마다 조금씩 달라서 생기는 차이