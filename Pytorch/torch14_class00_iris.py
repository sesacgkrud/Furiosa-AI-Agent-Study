# torch13_random_fix.py 베이스

# [목적] nn.Sequential 로 만들던 모델을 nn.Module 을 상속한 class Model 로 직접 만들기 (붓꽃 다중 분류)
#   nn.Sequential : 층을 위에서 아래로 순서대로만 통과시킨다
#   class Model   : __init__ 에 층을 만들어 두고, forward 에서 데이터가 지나가는 순서를 직접 정한다
#                   -> 같은 층 (self.relu) 을 여러 번 재사용하거나, Dropout 처럼 원하는 위치에 층을 끼워 넣기 쉽다
#
# [torch13_random_fix.py 에서 바뀐 부분]
#   1. nn.Sequential 모델은 주석 처리하고 class Model(nn.Module) 로 같은 구조를 만든다
#      __init__(self, input_dim, output_dim) : 입력 · 출력 크기를 인자로 받아서 다른 데이터에도 재사용 (torch14_class01 · 06 · 08)
#      super().__init__()                    : 부모 nn.Module 의 생성자 실행 (Day69 파이썬 클래스 상속과 같은 구조)
#      forward(self, x)                      : model(x) 를 부르면 자동으로 실행되는 순전파
#   2. linear2 와 linear3 사이에 nn.Dropout(0.2) 추가
#   3. model = Model(4, 3).to(DEVICE) : 입력 4 컬럼, 출력 3 클래스
#   데이터 · 랜덤 고정 · 훈련 · 평가 코드는 그대로 (설명은 torch12_multiple_00_iris.py · torch13_random_fix.py 주석)

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from sklearn.datasets import load_iris
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score
import random

########## 랜덤 고정 ##########
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##############################

USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch", torch.__version__, "사용 device :", DEVICE)

#1. 데이터
datasets = load_iris()
x = datasets.data
y = datasets.target

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=337,
    stratify=y
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)

#2. 모델 구성
# model = nn.Sequential(
#     nn.Linear(4, 64),
#     nn.ReLU(),
#     nn.Linear(64, 32),
#     nn.ReLU(),
#     nn.Linear(32, 32),
#     nn.ReLU(),
#     nn.Linear(32, 16),
#     nn.Linear(16, 3)
# ).to(DEVICE)

class Model(nn.Module):                         # nn.Module 상속 : model.parameters() · .to(DEVICE) · .eval() 등을 물려받는다
    def __init__(self, input_dim, output_dim):
# def model(input_dim, output_dim):
        super().__init__()
        # super(Model, self).__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2) # torch -> 0.2만큼 날리는 것 (tensor로 보면 0.8과 동일)
                                       # 훈련할 때 노드 출력의 20 % 를 랜덤으로 0 으로 만든다 (keras Dropout(0.2) 와 같다)
                                       # (TensorFlow 1 의 tf.nn.dropout 은 남길 비율 keep_prob 을 넣어서 0.8 로 썼다)
                                       # model.eval() 이면 Dropout 이 꺼져서 평가 · 예측 때는 모든 노드를 쓴다
        print("여기까지 실행되는지 확인")  # Model(4, 3) 으로 객체를 만들 때 한 번 출력된다
        
    # NotImplementedError: Module [Model] is missing the required "forward" function
    def forward(self, x):                       # model(x) 를 부르면 자동 실행, 층 순서를 직접 정한다
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)                     # linear2 + relu 다음에만 Dropout
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.linear5(x)                     # 마지막은 logit 그대로 (softmax 는 CrossEntropyLoss 안에서)
        return(x)

# model = Model(4, 3) # 실행 후 확인해보면 def __init__ 함수가 자동으로 실행 되어 메모리에 모두 올라가 있음

# RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cuda:0, different from other tensors on cpu (when checking argument in method wrapper_CUDA_addmm)
model = Model(4, 3).to(DEVICE)                  # 모델 안의 nn.Linear 가중치를 모두 GPU 로 옮긴다

#3. 컴파일, 훈련
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()
    hypothesis = model(x)
    loss = criterion(hypothesis, y)

    loss.backward()
    optimizer.step()

    return loss.item()

epochs = 200
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x_train, y_train)
    print("epochs: {}, loss: {}".format(epoch, loss))

#4. 평가, 예측
def evaluate(model, criterion, x, y):
    model.eval()

    with torch.no_grad():
        y_pred = model(x)
        loss2 = criterion(y_pred, y)
    return loss2.item()

last_loss = evaluate(model, criterion, x_test, y_test)
print("최종 loss :", last_loss)

y_predict = model(x_test)
print(y_predict[0])

y_predict = torch.argmax(y_predict, dim=1)
print(y_predict[0])

y_predict = y_predict.cpu().numpy()
print(y_predict[0])

y_test = y_test.detach().cpu().numpy()
acc = accuracy_score(y_test, y_predict)
print("acc :", acc)

# 여기까지 실행되는지 확인
# 최종 loss : 1.5894477201072732e-06
# tensor([ 75.5020, -18.9178, -79.2553], device='cuda:0',
#        grad_fn=<SelectBackward0>)
# tensor(0, device='cuda:0')
# 0
# acc : 1.0     <- 랜덤 고정이라 다시 실행해도 같은 값
