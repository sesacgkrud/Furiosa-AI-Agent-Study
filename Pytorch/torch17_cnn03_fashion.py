# torch17_cnn02_flatten.py 베이스 (+ FashionMNIST data)
#   (처음 메모는 "17-1 카피" 였지만 nn.Flatten 까지 들어 있어서 torch17_cnn02 와 같은 코드)

# [목적] CNN 을 FashionMNIST 에 쓰기 (torch16_4_fashion 의 DNN 과 비교)
#
# [torch17_cnn02_flatten.py 에서 바뀐 부분]
#   1. MNIST -> FashionMNIST, path 는 ./_data/torch/FashionMNIST
#   흑백 28 x 28 이라 Resize(56) · CNN(1) · 층 모양은 그대로

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score, mean_squared_error
import random
from torch.utils.data import TensorDataset, DataLoader
from torchvision.datasets import MNIST, FashionMNIST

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

path = './_data/torch/FashionMNIST'   # torch16_4 의 fashion/ 과 다른 폴더라 한 번 더 받는다
train_dataset = FashionMNIST(path, train = True, download = True, transform=transf)
test_dataset = FashionMNIST(path, train = False, download = True, transform=transf)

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

        self.flatten = nn.Flatten()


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
        # x = x.view(x.shape[0], -1)   # flatten
        x = self.flatten(x)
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

# epoch: 10, loss: 0.5026, acc:0.807, val_loss: 0.4456, val_acc: 0.827
# 최종 Loss : 0.4455802204985969
# 최종 Acc : tensor(0.8273, device='cuda:0')
# 10 epoch 에서는 DNN (torch16_4, 0.853) 보다 낮다, train acc 0.807 로 아직 덜 학습된 상태