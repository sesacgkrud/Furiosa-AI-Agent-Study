# Day78 - PyTorch Custom Dataset (Dataset 상속 · `__init__` · `__len__` · `__getitem__`) & MNIST CustomDataset + CNN

**학습 기간:** 2026-12-22

> 지금까지 x · y 를 합칠 때 쓰던 `TensorDataset` 대신 **`torch.utils.data.Dataset` 을 상속해서 Custom Dataset** 을 직접 만들었다. **`__init__` (data 준비) · `__len__` (전체 갯수) · `__getitem__` (index 번째 샘플)** 3 개 method 만 있으면 `DataLoader` 가 batch 로 묶어 준다.
>
> python list 를 그대로 돌려주면 batch 가 list 안의 float64 tensor 로 묶이는 것을 보고 (torch22_1), TensorDataset (torch22_2) · `__getitem__` 에서 샘플마다 Tensor 변환 (torch22_3) · **`__init__` 에서 한 번에 Tensor 변환** (torch22_4) 을 비교했다. 이진분류는 y 를 float32 (N, 1), 다중분류는 long 으로 바꾼다.
>
> 마지막으로 MNIST 를 **CustomDataset 으로 합치고** (`x.unsqueeze(1)` 로 channel 추가) DNN 대신 **torch17 CNN** 으로 분류했다 (torch23).

---

## 🎯 한눈에 보기

| 파일 | Dataset | `__getitem__` 이 돌려주는 것 | batch x 모양 |
|---|---|---|---|
| torch22_CustomDataset1 | MyDataset() (data 를 class 안에서 만듦) | python list `[1.0]`, int | `[tensor([2., 1.], dtype=torch.float64)]` (list 안의 float64) |
| torch22_CustomDataset2 | TensorDataset(x, y) (MyDataset 주석) | Tensor 를 index 로 자른 것 | `tensor([[4.], [3.]])` (2, 1) float32 |
| torch22_CustomDataset3 | MyDataset(x, y) | `torch.tensor(self.x[index])` 샘플마다 변환 | (2, 1) float32 |
| torch22_CustomDataset4 | MyDataset(x, y), `__init__` 에서 Tensor 변환 | `self.x[index], self.y[index]` | (2, 1) float32, y 도 (2, 1) float32 |
| torch23_CustomDataset5_Mnist | CustomDataset(x_train, y_train) | (x (1, 28, 28), y) | (32, 1, 28, 28) → CNN, val_acc 0.952 |

---

## 📖 핵심 학습 내용

### 1. Custom Dataset 기본 구조 (torch22_CustomDataset1)

```python
from torch.utils.data import Dataset, DataLoader

#1. Custom Dataset 만들기
class MyDataset(Dataset):
    def __init__(self):
        self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]  # 샘플 5 개, 각각 feature 1 개 (python list)
        self.y = [0, 1, 0, 1, 0]                # 정답 5 개 (0 · 1 이진분류)

    def __len__(self):                          # len(dataset) 이 부르는 method
        return len(self.x)

    def __getitem__(self, idx):                 # dataset[idx] 가 부르는 method
        return self.x[idx], self.y[idx]

#2. 인스턴스 생성
dataset = MyDataset()

#3. DataLoader에 넣음
loader = DataLoader(dataset, batch_size=2, shuffle=True)  # 5 개 / 2 -> batch 3 개 (2, 2, 1)

#4. 출력
for batch_idx, (xb, yb) in enumerate(loader):   # enumerate : (batch 번호, (x, y))
    print("========== 배치 :", batch_idx, "==========")
    print("x :", xb)
    print("y :", yb)

    # ========== 배치 : 0 ==========
    # x : [tensor([2., 1.], dtype=torch.float64)]
    # y : tensor([1, 0])
    # ========== 배치 : 1 ==========
    # x : [tensor([3., 5.], dtype=torch.float64)]
    # y : tensor([0, 0])
    # ========== 배치 : 2 ==========
    # x : [tensor([4.], dtype=torch.float64)]
    # y : tensor([1])
```

| method | 하는 일 |
|---|---|
| `__init__` | data 준비 |
| `__len__` | 전체 data 갯수 → DataLoader 가 batch 갯수 · index 범위를 정할 때 쓴다 |
| `__getitem__` | index 번째 샘플 (x, y) 하나 → DataLoader 가 batch_size 만큼 꺼내서 하나로 묶는다 |

- x 를 python list `[1.0]` 로 돌려주면 묶을 때 list 모양이 남고, python 실수는 float64 로 바뀐다 → `[tensor([2., 1.], dtype=torch.float64)]`
- shuffle=True 이고 SEED 를 고정하지 않아서 실행할 때마다 batch 순서가 다르다

### 2. TensorDataset 과 비교 (torch22_CustomDataset2)

```python
x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])  # (5, 1) float32
y = torch.tensor([0, 1, 0, 1, 0])               # (5,) int64

# dataset = MyDataset()
dataset = TensorDataset(x, y)                   # Dataset 을 직접 만들지 않고 TensorDataset 사용 (torch15 ~ 21 방식)

    # ========== 배치 : 0 ==========
    # x : tensor([[4.],
    #         [3.]])
    # y : tensor([1, 0])
    # ...
```

- TensorDataset 은 Tensor 를 index 로 잘라서 돌려주는 Dataset 이라 batch x 가 (batch, 1) float32 tensor 로 바로 묶인다
- 처음 출력 주석은 torch22_1 결과 (list 안의 float64) 를 그대로 적어 둔 것이라 실행 결과로 고쳤다

### 3. 인자로 받기 · `__getitem__` 에서 Tensor 변환 (torch22_CustomDataset3)

```python
x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
y = [0, 1, 0, 1, 0]

class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        # return self.x[idx], self.y[idx]
        return torch.tensor(self.x[index]), torch.tensor(self.y[index])  # [1.0] -> tensor([1.]) float32, 0 -> tensor(0) int64

dataset = MyDataset(x, y)
    # x : tensor([[4.],
    #         [1.]])
    # y : tensor([1, 0])
```

- x · y 를 class 밖에서 만들고 `__init__(self, x, y)` 로 받는다 → 다른 data 도 같은 class 로 쓸 수 있다
- `__getitem__` 은 샘플을 꺼낼 때마다 불려서 변환도 매번 일어난다

### 4. `__init__` 에서 한 번에 Tensor 변환 (torch22_CustomDataset4)

```python
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        # self.y = torch.tensor(y, dtype=torch.long)                    # 다중분류
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)    # 이진분류

    def __len__(self):
        return len(self.x)                      # 전체 data 갯수 반환

    def __getitem__(self, index):
        return self.x[index], self.y[index]     # 개별 샘플 반환
        # return torch.tensor(self.x[index]), torch.tensor(self.y[index])

    # x : tensor([[5.],
    #         [4.]])
    # y : tensor([[0.],
    #         [1.]])

print("==============================")
print(dataset[2])                               # (tensor([3.]), tensor([0.])) -> dataset[2] 가 __getitem__(2) 를 부른다
print(dataset.__getitem__(2))                   # (tensor([3.]), tensor([0.]))
print(len(dataset))                             # 5 -> len() 이 __len__() 을 부른다
print(dataset.__len__())                        # 5
```

| 문제 | y 변환 | 이유 |
|---|---|---|
| 이진분류 | `float32` + `reshape(-1, 1)` → (N, 1) | BCELoss 는 예측 (N, 1) 과 같은 모양 · 실수 정답 |
| 다중분류 | `long` | CrossEntropyLoss 정답은 정수 class index |

### 5. MNIST 를 CustomDataset 으로 + CNN (torch23_CustomDataset5_Mnist)

```python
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
        super(CNN, self).__init__()
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),  # (b, 1, 28, 28) -> (b, 64, 26, 26)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),  # (b, 64, 13, 13)
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = ...                # Conv2d(64, 32) -> (b, 32, 11, 11), MaxPool -> (b, 32, 5, 5)
        self.hidden_layer3 = ...                # Conv2d(32, 16) -> (b, 16, 3, 3), MaxPool -> (b, 16, 1, 1)
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*1*1, 32),              # torch17 은 56 x 56 이라 16*5*5, 여기는 28 x 28 이라 16*1*1 = 16
            nn.ReLU(),
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer5 = nn.Sequential(nn.Linear(32, 16), nn.ReLU())
        self.output_layer = nn.Linear(16, 10)

    def forward(self, x):
        ...
        x = x.view(x.shape[0], -1)              # Flatten : (b, 16, 1, 1) -> (b, 16)
        ...

model = CNN(1).to(DEVICE)
# epoch: 10, loss: 0.4088, acc:0.875, val_loss: 0.1628, val_acc: 0.952
# 최종 Loss : 0.16277991416313634
# 최종 Acc : tensor(0.9523, device='cuda:0')
```

- torch16_1 의 `reshape(-1, 784)` 펴기 대신 CustomDataset 의 `__init__` 에서 CNN 입력 모양 (N, 1, 28, 28) 을 만든다
- 처음에는 DNN 그대로 CustomDataset 에서 `reshape(-1, 28*28)` 로 펴서 돌렸고 (val_acc 0.958), 그다음 CNN 으로 바꿨다
- 같은 데이터에서 CNN 이 DNN 보다 낮았다 → 28 x 28 에 MaxPool 3 번이라 마지막이 (16, 1, 1) 로 작아져 Linear 에 16 개만 들어간다 (torch17_cnn01 은 56 x 56 이라 val_acc 0.986)
- 다시 실행하면 val_acc 0.950 → SEED 를 고정해도 GPU (cuDNN) Conv 연산은 실행마다 소수점이 조금 달라진다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch22_CustomDataset1.py` | Dataset 상속 MyDataset (`__init__` · `__len__` · `__getitem__`), DataLoader(batch_size=2, shuffle=True), enumerate 로 batch 출력 (list 안의 float64) |
| `Pytorch/torch22_CustomDataset2.py` | torch22_1 베이스, MyDataset 주석 · x, y Tensor 로 TensorDataset 비교 |
| `Pytorch/torch22_CustomDataset3.py` | torch22_1 베이스, `__init__(self, x, y)` 인자 · `__getitem__` 에서 torch.tensor 변환 |
| `Pytorch/torch22_CustomDataset4.py` | torch22_3 베이스, `__init__` 에서 Tensor 변환 (이진 float32 (N, 1) / 다중 long), dataset[2] · len(dataset) |
| `Pytorch/torch23_CustomDataset5_Mnist.py` | torch16_1 베이스, MNIST CustomDataset (unsqueeze(1) · long) + torch17 CNN (Linear(16*1*1, 32)) |
| `docs/Day78.md` | Day78 학습 기록 신규 작성 |
| `docs/Day76.md` | 하단 nav에 Day78 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day78 · docs/) / 진행도(78일, 98%) 갱신 (수정) |

---

## 💻 핵심 개념

```
class MyDataset(Dataset):                   torch.utils.data.Dataset 상속
    def __init__(self, x, y)                data 준비 (Tensor 변환은 여기서 한 번에)
    def __len__(self)                       len(dataset) -> 전체 갯수
    def __getitem__(self, index)            dataset[index] -> 샘플 (x, y) 하나
DataLoader(dataset, batch_size, shuffle)    __getitem__ 으로 꺼낸 샘플을 batch 로 묶는다
TensorDataset(x, y)                         Tensor 를 index 로 잘라 주기만 하는 기본 Dataset
y : float32 reshape(-1, 1) / long           이진분류 (BCELoss) / 다중분류 (CrossEntropyLoss)
x.unsqueeze(1)                              (N, 28, 28) -> (N, 1, 28, 28) CNN channel 차원
```

### DataLoader 가 batch 를 만드는 흐름

```
DataLoader ─ len(dataset) ─> index 섞기 (shuffle) ─> dataset[i] x batch_size ─> 묶기 ─> (x_batch, y_batch)
                                                     └ __getitem__(i)
```

---

## 성과

- Dataset 을 상속해서 `__init__` · `__len__` · `__getitem__` 으로 Custom Dataset 을 직접 만들었다
- `__getitem__` 이 돌려주는 type 에 따라 batch 모양 · dtype 이 달라지는 것 (list float64 vs Tensor float32) 을 확인했다
- Tensor 변환을 `__init__` 에서 한 번에 하고, 이진 · 다중분류에 맞게 y 를 바꾸는 방법을 정리했다
- MNIST 를 CustomDataset 으로 합쳐 CNN 으로 훈련했다 (val_acc 0.952)

---

## 💡 주요 학습 포인트

1. **Custom Dataset**: `Dataset` 상속 + `__init__` · `__len__` · `__getitem__` 3 개면 DataLoader 에 넣을 수 있다
2. **`dataset[i]` · `len(dataset)`**: 각각 `__getitem__(i)` · `__len__()` 을 부른다
3. **돌려주는 type**: python list 를 돌려주면 list 안의 float64 tensor 로 묶이므로 Tensor 로 돌려준다
4. **Tensor 변환 위치**: `__getitem__` 은 샘플마다 불리므로 `__init__` 에서 한 번에 바꿔 두는 것이 좋다
5. **y dtype**: 이진분류 float32 (N, 1), 다중분류 long
6. **CNN 입력**: CustomDataset 안에서 `unsqueeze(1)` 로 channel 차원을 붙인다
7. **Linear 입력 크기**: 입력 image 크기가 바뀌면 Conv · MaxPool 뒤 크기를 다시 계산해야 한다 (56 → 16*5*5, 28 → 16*1*1)

---

[⬅️ Day76](Day76.md) · [🏠 전체 목차](../README.md) · [Day80 ➡️](Day80.md)
