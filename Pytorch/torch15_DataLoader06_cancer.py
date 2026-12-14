# torch14_class06_cancer.py 베이스

# [목적] TensorDataset · DataLoader 로 데이터를 batch 단위로 나눠서 유방암 이진 분류 모델을 훈련 · 평가하기
#   torch14 까지 : train 512 개를 한 번에 model 에 넣어서 epoch 1 번 = 가중치 갱신 1 번
#   torch15      : batch_size=100 으로 나눠서 epoch 1 번 = 가중치 갱신 6 번 (100, 100, 100, 100, 100, 12 개)
#
# [torch14_class06_cancer.py 에서 바뀐 부분]
#   1. TensorDataset(x, y) : x 와 y 를 하나의 데이터셋으로 묶는다 -> train_set[0] 은 (x, y) 튜플
#   2. DataLoader(train_set, batch_size=100, shuffle=True) : batch 단위로 꺼내 주는 반복 가능한 객체 (iterable)
#      인덱스로 꺼낼 수 없고 for 문이나 iter() · next() 로 꺼낸다
#   3. train(model, criterion, optimizer, loader) : for x_batch, y_batch in loader 로 batch 마다 갱신, batch loss 평균을 반환
#   4. evaluate(model, criterion, loader) : batch 별 예측 · 정답을 리스트에 모아 torch.cat 으로 합치고 (평균 loss, 예측, 정답) 반환
#   5. 반올림은 torch.round 대신 .numpy() 로 바꾼 다음 np.round
#   그 밖에 친구 코드 차이 : linear3 다음 활성화 함수를 nn.SiLU() 로, 모델 생성 때 print("확인~~"),
#                          train_size=0.9 -> test_size=0.1 (같은 분할)

import random
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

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
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE) # torch : 2.15.0+cu132 사용 DEVICE : cuda

#1. 데이터
datasets = load_breast_cancer()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(x, y, test_size=0.1, shuffle=True, stratify=y, random_state=337)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.float32).unsqueeze(1).to(DEVICE)

print(x_train.dtype)                            # torch.float32
print(type(x_train))                            # <class 'torch.Tensor'>
print(x_train.shape, y_train.shape)             # torch.Size([512, 30]) torch.Size([512, 1])
print(x_test.size(), y_test.size())             # torch.Size([57, 30]) torch.Size([57, 1])


############## torch 데이터셋 만들기 ##################

from torch.utils.data import TensorDataset # x, y 합치기
from torch.utils.data import DataLoader # batch 정의

# 1) x 와 y 를 합친다
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

print(train_set)                                # <torch.utils.data.dataset.TensorDataset object at 0x7a049817ef50>
print(type(train_set))                          # <class 'torch.utils.data.dataset.TensorDataset'>
print(len(train_set))                           # 512 (train 데이터 개수)

print(train_set[0])                             # (tensor([-0.6325, -0.2354, ...], device='cuda:0'), tensor([1.], device='cuda:0'))
print(train_set[0][0])                          # 첫 번째 데이터의 x : 30 개 값
print(train_set[0][1])                          # 첫 번째 데이터의 y : tensor([1.], device='cuda:0')

# 2) batch 를 정의한다
#    shuffle=True : epoch 마다 데이터를 섞은 다음 batch 로 나눈다 (test 는 순서 그대로 shuffle=False)
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)

print(train_loader)                             # <torch.utils.data.dataloader.DataLoader object at 0x7a0498483e90>
print(len(train_loader))                        # 6 (batch 개수, 512 / 100 -> 100, 100, 100, 100, 100, 12 개)

# DataLoader 는 인덱스로 꺼낼 수 없다
# print(train_loader[0]) # TypeError: 'DataLoader' object is not subscriptable
# print(train_loader[0][0]) # TypeError: 'DataLoader' object is not subscriptable

"""
print("====================이터레이터블=====================")

# DataLoader는 반복 가능한 객체(Iterable)이므로 for문으로 배치 데이터를 가져올 수 있음
for aaa in train_loader:
    print(aaa)
    break

    
# iter()를 사용하면 DataLoader의 이터레이터 생성
bbb = iter(train_loader)

# next()를 사용하면 다음 배치 데이터를 하나씩 가져옴
# aaa = bbb.next() # Python 버전이 올라가면서 .next() 대신 내장 함수 next()를 사용
aaa = next(bbb)
print(aaa)
"""

#2. 모델 구성
class Model(nn.Module):                         # torch14_class06_cancer.py 와 같은 구조 (linear3 다음만 SiLU)
    def __init__(self, input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__() # 위와 같은 코드

        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)

        self.sigmoid = nn.Sigmoid()
        self.relu = nn.ReLU()
        self.silu = nn.SiLU()                   # SiLU(x) = x * sigmoid(x), ReLU 와 비슷하지만 0 근처가 부드럽다
        self.dropout = nn.Dropout(0.2)

        print("확인~~")                         # Model(30, 1) 로 객체를 만들 때 한 번 출력된다

    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.silu(x)
        x = self.linear4(x)
        x = self.linear5(x)
        x = self.sigmoid(x)
        return x

model = Model(30, 1).to(DEVICE)


#3. 컴파일, 훈련
criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)


def train(model, criterion, optimizer, loader):
    # model.train()                           # 새로 만든 모델은 기본이 훈련 모드라 없어도 된다 (evaluate 는 훈련이 끝난 뒤 한 번만 부른다)
    total_loss = 0                              # 한 epoch 동안 batch loss 를 더해 둔다

    for x_batch, y_batch in loader:             # batch 6 개를 차례대로 꺼낸다

        optimizer.zero_grad()                   # 기울기는 누적되므로 batch 마다 초기화
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()                        # 가중치 갱신 -> epoch 1 번에 6 번 갱신
        total_loss += loss.item()

    return total_loss / len(loader)             # batch loss 의 평균

epochs = 200
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print("epoch: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, loader):
    model.eval()

    total_loss = 0

    y_predict = []                              # batch 별 예측값을 모아 둘 리스트
    y_test2 = []                                # batch 별 정답을 모아 둘 리스트

    with torch.no_grad():

        for x_batch, y_batch in loader:         # test 57 개라 batch 1 개

            y_pred = model(x_batch)

            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()

            y_predict.append(y_pred)
            y_test2.append(y_batch)

    # torch.cat : 리스트에 모은 batch Tensor 들을 dim=0 (데이터 개수 방향) 으로 이어 붙인다 -> (57, 1)
    y_predict = torch.cat(y_predict, dim=0)
    y_test2 = torch.cat(y_test2, dim=0)

    return total_loss / len(loader), y_predict, y_test2

last_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)
print('최종 Loss: ', last_loss)
# print(y_predict)
# print(y_test2)

y_predict = y_predict.detach().cpu().numpy()    # no_grad 안에서 예측해 .detach() 는 없어도 되지만 붙여도 같다

y_predict = np.round(y_predict)                 # numpy 로 바꾼 다음이라 torch.round 대신 np.round

y_test2 = y_test2.cpu().numpy()

acc = accuracy_score(y_test2, y_predict)
print("acc :", acc)

# 확인~~
# 최종 Loss:  2.013155460357666
# acc : 0.9649122807017544     <- test 57 개 중 55 개 맞힘, 랜덤 고정이라 다시 실행해도 같은 값
#   마지막 train loss 는 약 0.0000007 인데 test loss 는 2.01 -> 훈련 데이터에 과적합
#   torch14_class06_cancer.py 와 acc 는 같지만, batch 로 갱신 횟수가 6 배라 train loss 는 더 작고 test loss 는 더 크다
