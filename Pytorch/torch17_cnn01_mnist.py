# torch16_3_mnist_dropout.py 베이스

# [목적] DNN 대신 nn.Conv2d · nn.MaxPool2d 로 CNN 을 만들어 MNIST 분류하기 (keras Conv2D · MaxPooling2D 와 같은 구조)
#
# [torch16_3_mnist_dropout.py 에서 바뀐 부분]
#   1. transforms 에 Resize(56) 추가 : 28 x 28 -> 56 x 56
#      Lambda(view(-1)) 는 주석 처리 -> image 모양 (1, 56, 56) 그대로 model 에 넣는다
#   2. class DNN -> class CNN(num_features) : num_features 는 입력 channel 수 (흑백 1)
#      hidden_layer1 ~ 3 : Conv2d -> ReLU -> MaxPool2d -> Dropout
#      (b, 1, 56, 56) -> (b, 64, 27, 27) -> (b, 32, 12, 12) -> (b, 16, 5, 5)
#   3. forward 에서 x.view(x.shape[0], -1) 로 펴서 (b, 400) -> Linear(400, 32) -> Linear(32, 16) -> Linear(16, 10)
#   4. model = CNN(1).to(DEVICE)
#   훈련 · 평가 코드는 그대로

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
from torchvision.transforms import Compose, ToTensor, Lambda, Resize  # Resize 추가
transf = Compose([
    Resize(56),                                 # (28, 28) -> (56, 56) image 크기를 키운다 (보간), 장 수를 늘리는 증폭 (augmentation) 이 아니다
    ToTensor(),                                 # (1, 56, 56) (channel, 세로, 가로), CNN 이라 Lambda 로 펴지 않는다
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
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),  # (b, 1, 56, 56) -> (b, 64, 54, 54) : padding 없이 56 - 3 + 1 = 54
            # Conv2d(입력 channel, 출력 channel = filter 수, kernel_size, stride)

            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),  # (b, 64, 27, 27) : 2 x 2 중 최댓값, 크기 절반
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size = (3, 3), stride = 1),  # (b, 64, 27, 27) -> (b, 32, 25, 25)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2)),  # (b, 32, 12, 12) : 25 // 2 = 12, stride 를 안 주면 kernel_size 와 같은 2
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size = (3, 3), stride = 1),  # (b, 32, 12, 12) -> (b, 16, 10, 10)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2,2)),  # (b, 16, 5, 5)
            nn.Dropout(p= 0.2)

        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*5*5, 32),              # 16 * 5 * 5 = 400 -> 32 (Linear 입력은 직접 계산해서 맞춘다)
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
        x = x.view(x.shape[0], -1)              # Flatten : (b, 16, 5, 5) -> (b, 400), 첫 번째 batch 차원만 남기고 펴기
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)                       # num_features = 입력 channel 수 (흑백 1)
# Conv2d 는 channel 만 알면 되고 세로 · 가로 크기는 몰라도 된다
# torch image 순서는 (batch, channel, 세로, 가로) (keras 는 channel 이 마지막)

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

# epoch: 10, loss: 0.1154, acc:0.965, val_loss: 0.0472, val_acc: 0.986
# 최종 Loss : 0.047213662124727815
# 최종 Acc : tensor(0.9859, device='cuda:0')
# DNN (torch16_3, val_acc 0.964) 보다 val_acc 가 높다, 대신 image 를 키우고 Conv 연산이 많아 훈련 시간이 더 걸린다
# 같은 코드를 다시 실행하면 0.9836 -> SEED 를 고정해도 GPU (cuDNN) Conv 연산은 실행마다 소수점이 조금 달라진다