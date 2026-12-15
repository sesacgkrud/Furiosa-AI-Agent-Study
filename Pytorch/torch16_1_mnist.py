# torch15_DataLoader00_iris.py 이어서 (새 data MNIST, 새 train / evaluate 구조)

# [목적] torchvision 의 MNIST (손글씨 숫자 0 ~ 9) 를 DNN 으로 다중 분류하기
#   x : 28 x 28 흑백 image / y : 0 ~ 9 숫자 (10 class), train 60000 장 / test 10000 장
#
# [새로 나온 부분]
#   1. from torchvision.datasets import MNIST : MNIST(path, train=True / False, download=True) 로 받아서 쓴다
#      dataset[i] 는 (PIL image, 정답) tuple, 전체는 .data (uint8 Tensor) · .targets 로 꺼낸다
#   2. /255. 로 0 ~ 1 scaling, reshape(-1, 784) · view(-1, 784) 로 한 줄로 펴서 TensorDataset · DataLoader(batch_size=32)
#   3. class DNN : 층마다 nn.Sequential(Linear, ReLU) 블록으로 묶고 forward 에서 블록을 차례로 통과
#   4. train / evaluate 함수가 (평균 loss, 평균 acc) 를 함께 반환
#      batch 마다 x_batch · y_batch 를 .to(DEVICE) 로 GPU 에 올리고, argmax 결과와 정답을 비교해 acc 를 계산
#   5. epoch 마다 train -> evaluate 를 해서 loss · acc · val_loss · val_acc 를 출력 (keras 의 validation_data 와 비슷)
#   (import 의 train_test_split · StandardScaler · accuracy_score · mean_squared_error 는 쓰지 않는다)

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
path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True)
test_dataset = MNIST(path, train = False, download = True)

print(train_dataset)                            # Dataset MNIST / Number of datapoints: 60000 / Root location: ./_data/torch/ / Split: Train
print(type(train_dataset))                      # <class 'torchvision.datasets.mnist.MNIST'>
print(train_dataset[59999])                     # (<PIL.Image.Image image mode=L size=28x28 at 0x721595C72110>, 8) -> (image, 정답) tuple

image, label = train_dataset[59999]
print(image)                                    # <PIL.Image.Image image mode=L size=28x28 at 0x721595C72610> (mode=L : 흑백)
print(label)                                    # 8
print(np.array(image))                          # 28 x 28 pixel 값 0 ~ 255 (uint8)
print(np.array(image).shape)                    # (28, 28)

x_train, y_train = train_dataset.data/255., train_dataset.targets  # .data : image 전체 uint8 Tensor, /255. -> 0 ~ 1 실수
x_test, y_test = test_dataset.data/255., test_dataset.targets

# print(x_train)
# print(y_train)

print(x_train.shape, y_train.shape)             # torch.Size([60000, 28, 28]) torch.Size([60000])
print(np.min(x_train.numpy()), np.max(x_train.numpy()))  # 0.0 1.0

########## reshape (28, 28) -> (784,) ##########
x_train = x_train.reshape(-1,784)               # (60000, 28, 28) -> (60000, 784) 한 줄로 펴기
x_test = x_test.view(-1, 784)                   # view 도 reshape 처럼 모양만 바꾼다 (memory 가 연속일 때만 가능)
print(x_train.shape)                            # torch.Size([60000, 784])
print(x_test.shape)                             # torch.Size([10000, 784])

# 1) x 와 y 를 합친다 (torch15 와 같은 TensorDataset)
train_dset = TensorDataset(x_train, y_train)
test_dset = TensorDataset(x_test, y_test)

# 2) batch 를 정의한다
train_loader = DataLoader(train_dset, batch_size = 32, shuffle = True,)  # 60000 / 32 -> batch 1875 개
test_loader = DataLoader(test_dset, batch_size = 32, shuffle = False,)  # 10000 / 32 -> batch 313 개

#2. 모델 구성
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()             # super().__init__() 와 같은 코드 (Day69)

        self.hidden_layer1 = nn.Sequential(     # nn.Sequential 로 Linear + ReLU 를 한 블록으로 묶는다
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
        self.output_layer = nn.Linear(32, 10)   # 0 ~ 9 숫자 10 class (logit)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = DNN(784).to(DEVICE)                     # 입력 28 * 28 = 784 pixel

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 1e-4)  # 1e-4 = 0.0001

def train(model, criterion, optimizer, loader):
    model.train()                               # 훈련 mode : Dropout · BatchNorm 을 켠다
    epoch_loss = 0
    epoch_acc = 0

    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)  # batch 마다 GPU 로 (torch15 는 data 전체를 미리 .to(DEVICE))

        optimizer.zero_grad()

        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)

        loss.backward()
        optimizer.step()

        y_predict = torch.argmax(hypothesis, 1)  # 10 개 logit 중 가장 큰 위치 = 예측 숫자 (softmax 는 CrossEntropyLoss 안에서)
        acc = (y_predict == y_batch).float().mean()  # 맞으면 True -> 1.0, 평균 = batch 정확도

        epoch_loss += loss.item()
        epoch_acc += acc                        # .item() 없이 GPU Tensor 로 더해서 Acc 가 tensor(..., device='cuda:0') 로 나온다

    return epoch_loss / len(loader), epoch_acc / len(loader)  # batch 평균 loss · acc

def evaluate(model, criterion, loader):
    model.eval()                                # 평가 mode : Dropout · BatchNorm 을 끈다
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
    loss, acc = train(model, criterion, optimizer, train_loader)  # evaluate 가 eval() 로 바꿔 두므로 train 안에서 epoch 마다 model.train() 으로 다시 켠다
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss: {loss:.4f}, acc:{ acc:.3f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.3f}')

#4. 평가, 예측
loss, acc = evaluate(model, criterion, test_loader)  # 마지막 epoch 의 val_loss · val_acc 와 같은 값
print("==========================================")
print("최종 Loss :", loss)
print("최종 Acc :", acc)

# epoch: 10, loss: 0.1137, acc:0.967, val_loss: 0.1375, val_acc: 0.958
# 최종 Loss : 0.1374906473525297
# 최종 Acc : tensor(0.9584, device='cuda:0')
# train_dataset[59999] 의 정답은 8 (MNIST 는 순서가 고정이라 항상 8, 처음 주석의 5 는 잘못 적은 값)
# EPOCH 10, lr 1e-4 로 val_acc 0.958