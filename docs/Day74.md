# Day74 - PyTorch transforms · Dropout · CNN (Conv2d · MaxPool2d · nn.Flatten) 으로 MNIST · FashionMNIST · CIFAR10 · CIFAR100 분류 & torchinfo summary

**학습 기간:** 2026-12-16

> Day73 의 MNIST DNN 에서 `.data / 255.` · reshape 대신 **`transforms.Compose([ToTensor(), Lambda(lambda x : x.view(-1))])`** 로 전처리해 MNIST Dataset 을 그대로 DataLoader 에 넣었고 (torch16_2), 블록마다 **Dropout** 을 넣은 다음 (torch16_3) 같은 DNN 을 FashionMNIST · CIFAR10 · CIFAR100 에 썼다 (torch16_4 ~ 6).
>
> **`nn.Conv2d` · `nn.MaxPool2d`** 로 CNN 을 만들고 `Resize(56)` 로 키운 이미지를 넣었다 (torch17_cnn01). `x.view(x.shape[0], -1)` 대신 **`nn.Flatten()`** 층으로 바꾸고 (torch17_cnn02) 같은 CNN 을 FashionMNIST · CIFAR10 · CIFAR100 에 썼다 (torch17_cnn03 ~ 05). 마지막으로 **torchinfo `summary`** 로 층별 출력 모양과 parameter 수 37,258 개를 확인했다 (torch18).

---

## 🎯 한눈에 보기

| 파일 | 데이터 | 모델 | 결과 (EPOCH 10, val_acc) |
|---|---|---|---|
| (Day73 torch16_1_mnist, 비교용) | MNIST (흑백 28 x 28, 10 class) | DNN 784 -> 128 -> 128 -> 64 -> 64 -> 32 -> 10 | 0.958 |
| torch16_2_mnist_transforms | MNIST (transforms) | 같은 DNN | 0.958 (16_1 과 완전히 같음) |
| torch16_3_mnist_dropout | MNIST | DNN + Dropout(0.2) | 0.964 |
| torch16_4_fashion | FashionMNIST (흑백 28 x 28, 10 class) | DNN + Dropout | 0.853 |
| torch16_5_cifar10 | CIFAR10 (color 32 x 32, 10 class) | DNN(32*32*3) + Dropout | 0.412 |
| torch16_6_cifar100 | CIFAR100 (color 32 x 32, 100 class) | DNN + Dropout, 출력 100 | 0.085 |
| torch17_cnn01_mnist | MNIST (Resize 56) | CNN(1) Conv2d · MaxPool2d · view | 0.986 |
| torch17_cnn02_flatten | MNIST (Resize 56) | CNN(1) + nn.Flatten | 0.983 |
| torch17_cnn03_fashion | FashionMNIST (Resize 56) | CNN(1) | 0.827 |
| torch17_cnn04_cifar10 | CIFAR10 (Resize 56) | CNN(3) | 0.485 |
| torch17_cnn05_cifar100 | CIFAR100 (Resize 56) | CNN(3), 출력 100 | 0.112 |
| torch18_summary | MNIST | CNN(1) + nn.Flatten | summary 만 (Total params 37,258) |

- DNN (torch16) 은 SEED = 333 으로 다시 실행해도 소수점까지 같다
- CNN (torch17) 은 SEED 를 고정해도 GPU (cuDNN) Conv 연산 때문에 실행마다 소수점이 조금 달라진다 (cnn01 다시 실행 0.9836 · 0.9843)

---

## 📖 핵심 학습 내용

### 1. transforms 로 전처리 (torch16_2_mnist_transforms)

```python
from torchvision.transforms import Compose, ToTensor, Lambda
transf = Compose([
    ToTensor(),
    Lambda(lambda x : x.view(-1))
])
# ToTensor() : PIL image -> Tensor
#   - image 형태 : (28, 28) -> (1, 28, 28) (channel, 세로, 가로)
#   - 자료형 : uint8 -> float32
#   - pixel 범위 : 0 ~ 255 -> 0 ~ 1 (16_1 의 /255. 역할)

train_dataset = MNIST(path, train = True, download = True, transform=transf)
test_dataset = MNIST(path, train = False, download = True, transform=transf)

train_loader = DataLoader(train_dataset, batch_size = 32, shuffle = True,)
```

- `Compose` : 여러 변환을 순서대로 묶는다, `Lambda(view(-1))` 는 16_1 의 `reshape(-1, 784)` 역할
- `transform=` 으로 넘기면 data 를 꺼낼 때마다 image 1 장씩 변환 → `.data` · `TensorDataset` 없이 MNIST Dataset 을 바로 DataLoader 에
- 결과가 16_1 과 소수점까지 완전히 같다 (ToTensor 의 0 ~ 1 변환 = `.data/255.`)

### 2. Dropout · 다른 이미지 데이터 (torch16_3 ~ 6)

```python
self.hidden_layer1 = nn.Sequential(
    nn.Linear(num_features, 128),
    nn.ReLU(),
    nn.Dropout(p= 0.2)          # hidden_layer1 ~ 4 에 추가, hidden_layer5 는 없음
)
```

| 파일 | 바뀐 부분 | 결과 |
|---|---|---|
| torch16_3_mnist_dropout | 블록마다 `nn.Dropout(p= 0.2)` | train acc 0.955 < val_acc 0.964 (Dropout 은 훈련 때만), 16_2 의 0.958 보다 조금 오름 |
| torch16_4_fashion | `FashionMNIST`, path `./_data/torch/fashion/`, `DNN(28*28)` | 0.853 |
| torch16_5_cifar10 | `CIFAR10`, path `./_data/torch/cifar10/`, `DNN(32*32*3)` (color (32, 32, 3) -> (3, 32, 32) -> (3072,)) | 0.412 |
| torch16_6_cifar100 | `CIFAR100` (path 는 cifar10/ 그대로), `nn.Linear(32, 100)` | 0.085 (찍으면 0.01) |

- image 를 한 줄로 펴서 DNN 에 넣으면 위치 정보가 사라져 color image 는 acc 가 낮다 → torch17 CNN

### 3. CNN : Conv2d · MaxPool2d · Resize (torch17_cnn01_mnist)

```python
from torchvision.transforms import Compose, ToTensor, Lambda, Resize
transf = Compose([
    Resize(56),     # (28, 28) -> (56, 56)
    ToTensor(),     # (1, 56, 56)
    # Lambda(lambda x : x.view(-1))   # cnn 할것이기 때문에 지움
])

class CNN(nn.Module):
    def __init__(self, num_features):
        super(CNN, self).__init__()
        # model.add(Conv2D(64, (3,3), input_shape = (56, 56, 1)))
        self.hidden_layer1 = nn.Sequential(
            nn.Conv2d(num_features, 64, kernel_size = (3,3), stride = 1),  # (b, 1, 56, 56) -> (b, 64, 54, 54)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2), stride = 2),               # (b, 64, 27, 27)
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer2 = nn.Sequential(
            nn.Conv2d(64, 32, kernel_size = (3, 3), stride = 1),           # (b, 32, 25, 25)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2, 2)),                            # (b, 32, 12, 12)
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer3 = nn.Sequential(
            nn.Conv2d(32, 16, kernel_size = (3, 3), stride = 1),           # (b, 16, 10, 10)
            nn.ReLU(),
            nn.MaxPool2d(kernel_size = (2,2)),                             # (b, 16, 5, 5)
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer4 = nn.Sequential(
            nn.Linear(16*5*5, 32),                                         # 400 -> 32
            nn.ReLU(),
            nn.Dropout(p= 0.2)
        )
        self.hidden_layer5 = nn.Sequential(nn.Linear(32, 16), nn.ReLU())  # (문서에서만 한 줄로 줄임)
        self.output_layer = nn.Linear(16, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        x = self.hidden_layer2(x)
        x = self.hidden_layer3(x)
        x = x.view(x.shape[0], -1)   # (b, 16, 5, 5) -> (b, 400)
        x = self.hidden_layer4(x)
        x = self.hidden_layer5(x)
        x = self.output_layer(x)
        return x

model = CNN(1).to(DEVICE)
# epoch: 10, loss: 0.1154, acc:0.965, val_loss: 0.0472, val_acc: 0.986
```

| 부분 | 의미 |
|---|---|
| `Resize(56)` | image 크기를 키운다 (보간), 장 수를 늘리는 증폭 (augmentation) 이 아니다 |
| `nn.Conv2d(입력 channel, 출력 channel = filter 수, kernel_size, stride)` | padding 없이 56 - 3 + 1 = 54 |
| `nn.MaxPool2d(kernel_size = (2, 2))` | 2 x 2 중 최댓값, stride 를 안 주면 kernel_size 와 같은 2 → 25 // 2 = 12 |
| `CNN(1)` | num_features = 입력 channel 수 (흑백 1), Conv2d 는 channel 만 알면 되고 세로 · 가로 크기는 몰라도 된다 |
| `nn.Linear(16*5*5, 32)` | Linear 입력은 마지막 Conv 출력 모양을 직접 계산해서 맞춘다 |
| 이미지 순서 | torch `(batch, channel, 세로, 가로)` · keras `(batch, 세로, 가로, channel)` |

- DNN (torch16_3, 0.964) 보다 val_acc 0.986 으로 높다, 대신 image 를 키우고 Conv 연산이 많아 훈련 시간이 더 걸린다

### 4. nn.Flatten · CNN 을 다른 데이터에 (torch17_cnn02 ~ 05)

```python
self.flatten = nn.Flatten()          # __init__ 에 추가

def forward(self, x):
    ...
    # x = x.view(x.shape[0], -1)   # flatten
    x = self.flatten(x)              # (b, 16, 5, 5) -> (b, 400)
```

| 파일 | 바뀐 부분 | CNN 결과 | 같은 데이터 DNN (torch16) |
|---|---|---|---|
| torch17_cnn02_flatten | `nn.Flatten()` (= `view(x.shape[0], -1)`, keras `Flatten()`) | 0.983 | - |
| torch17_cnn03_fashion | `FashionMNIST`, path `./_data/torch/FashionMNIST` | 0.827 | 0.853 |
| torch17_cnn04_cifar10 | `CIFAR10`, path `./_data/torch/CIFAR10`, `CNN(3)` (b, 3, 56, 56) | 0.485 | 0.412 |
| torch17_cnn05_cifar100 | `CIFAR100`, path `./_data/torch/CIFAR100`, `nn.Linear(16, 100)` | 0.112 | 0.085 |

- Flatten 은 가중치가 없어서 cnn01 과 같은 model, 결과 차이 (0.9859 / 0.9832) 는 GPU Conv 연산이 실행마다 조금 달라서 생긴다
- color image (CIFAR10 · CIFAR100) 는 CNN 이 DNN 보다 높다, FashionMNIST 는 10 epoch 에서 CNN 이 아직 덜 학습됨 (train acc 0.807)
- cnn03 ~ 05 는 처음 메모가 "17-1 카피" 였지만 nn.Flatten 까지 들어 있어서 cnn02 (cnn05 는 cnn04) 베이스로 정리했다

### 5. torchinfo summary (torch18_summary)

```python
model = CNN(1).to(DEVICE)

# model.summary()   # keras 와 달리 nn.Module 에는 summary() 메서드가 없다 -> AttributeError
# print(model)      # 층 구성만 출력 (출력 모양 · parameter 수는 안 나온다)

print("#############################################")
# pip install torchinfo   (torchinfo 1.8.0)
from torchinfo import summary
summary(model, (32, 1, 56, 56))

exit()
```

```
Layer (type:depth-idx)                   Output Shape              Param #
==========================================================================================
CNN                                      [32, 10]                  --
├─Sequential: 1-1                        [32, 64, 27, 27]          --
│    └─Conv2d: 2-1                       [32, 64, 54, 54]          640
│    └─MaxPool2d: 2-3                    [32, 64, 27, 27]          --
├─Sequential: 1-2                        [32, 32, 12, 12]          --
│    └─Conv2d: 2-5                       [32, 32, 25, 25]          18,464
├─Sequential: 1-3                        [32, 16, 5, 5]            --
│    └─Conv2d: 2-9                       [32, 16, 10, 10]          4,624
├─Flatten: 1-4                           [32, 400]                 --
├─Sequential: 1-5                        [32, 32]                  --
│    └─Linear: 2-13                      [32, 32]                  12,832
├─Sequential: 1-6                        [32, 16]                  --
│    └─Linear: 2-16                      [32, 16]                  528
├─Linear: 1-7                            [32, 10]                  170
==========================================================================================
Total params: 37,258
Trainable params: 37,258
Non-trainable params: 0
Total mult-adds (Units.MEGABYTES): 444.23
Estimated Total Size (MB): 53.87
(ReLU · Dropout 줄은 문서에서만 생략)
```

| parameter 계산 | |
|---|---|
| Conv2d 1 | 1 * 64 * 3 * 3 + 64 = 640 (입력 channel * filter 수 * kernel + bias) |
| Conv2d 2 | 64 * 32 * 3 * 3 + 32 = 18,464 |
| Conv2d 3 | 32 * 16 * 3 * 3 + 16 = 4,624 |
| Linear | 400 * 32 + 32 = 12,832 · 32 * 16 + 16 = 528 · 16 * 10 + 10 = 170 |
| 합계 | 37,258 |

- keras 와 달리 nn.Module 에는 `summary()` 가 없다, `print(model)` 은 층 구성만 나온다
- `summary(model, (batch, channel, 세로, 가로))` : forward 를 한 번 돌려서 층별 출력 모양 · parameter 수를 보여준다
- ReLU · MaxPool2d · Dropout · Flatten 은 가중치가 없어서 Param # 가 `--`
- `exit()` 로 끝나서 아래 훈련 코드는 실행되지 않는다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch16_2_mnist_transforms.py` | torch16_1 베이스, `Compose([ToTensor(), Lambda(view(-1))])` · `transform=` 으로 Dataset 을 바로 DataLoader 에 |
| `Pytorch/torch16_3_mnist_dropout.py` | torch16_2 베이스, nn.Sequential 블록에 `nn.Dropout(p= 0.2)` |
| `Pytorch/torch16_4_fashion.py` | torch16_3 베이스, FashionMNIST DNN |
| `Pytorch/torch16_5_cifar10.py` | torch16_4 베이스, CIFAR10 DNN (`DNN(32*32*3)`) |
| `Pytorch/torch16_6_cifar100.py` | torch16_5 베이스, CIFAR100 DNN (출력 100) |
| `Pytorch/torch17_cnn01_mnist.py` | torch16_3 베이스, `Resize(56)`, class CNN (Conv2d · MaxPool2d · Dropout), `x.view(x.shape[0], -1)` |
| `Pytorch/torch17_cnn02_flatten.py` | torch17_cnn01 베이스, `nn.Flatten()` |
| `Pytorch/torch17_cnn03_fashion.py` | torch17_cnn02 베이스, FashionMNIST CNN |
| `Pytorch/torch17_cnn04_cifar10.py` | torch17_cnn02 베이스, CIFAR10 CNN (`CNN(3)`) |
| `Pytorch/torch17_cnn05_cifar100.py` | torch17_cnn04 베이스, CIFAR100 CNN (출력 100) |
| `Pytorch/torch18_summary.py` | torch17_cnn02 베이스, torchinfo `summary(model, (32, 1, 56, 56))` · `exit()` |
| `docs/Day74.md` | Day74 학습 기록 신규 작성 |
| `docs/Day73.md` | 하단 nav에 Day74 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day74 · _data/torch/ · docs/) / 진행도(74일, 93%) 갱신 (수정) |

---

## 💻 핵심 개념

```
MNIST(path, train=True, download=True, transform=transf)   transform 은 꺼낼 때마다 image 1 장씩 적용
FashionMNIST / CIFAR10 / CIFAR100                          같은 방식으로 받는 다른 image 데이터
Compose([ToTensor(), Lambda(...)])                         변환 묶기, ToTensor : (H, W) 0 ~ 255 -> (1, H, W) 0 ~ 1
Resize(56)                                                 image 크기 키우기 (보간)
nn.Conv2d(in_channel, out_channel, kernel_size, stride)    출력 크기 = 입력 - kernel + 1 (padding 없음, stride 1)
nn.MaxPool2d(kernel_size=(2, 2))                           크기 절반 (stride 기본값 = kernel_size)
x.view(x.shape[0], -1) / nn.Flatten()                      (b, C, H, W) -> (b, C*H*W)
summary(model, (b, C, H, W))                               torchinfo 층별 출력 모양 · parameter 수
```

### DNN 과 CNN 입력 모양

```
DNN : image (1, 28, 28) ─ Lambda view(-1) ─> (784,)      ─> Linear
CNN : image (1, 28, 28) ─ Resize(56) ─> (1, 56, 56)      ─> Conv2d -> MaxPool2d ... -> Flatten (400,) -> Linear
```

---

## 성과

- transforms (ToTensor · Lambda) 로 바꿔도 Day73 의 `.data / 255.` + reshape 와 결과가 같은 것을 확인했다
- Dropout 을 넣은 DNN 을 FashionMNIST · CIFAR10 · CIFAR100 에 써서 데이터별 난이도를 비교했다
- Conv2d · MaxPool2d 로 CNN 을 만들어 층별 출력 모양을 직접 계산하고 summary 로 확인했다
- color image (CIFAR10 · CIFAR100) 에서 CNN 이 DNN 보다 높은 것을 비교했다

---

## 💡 주요 학습 포인트

1. **transforms**: `Compose` 로 묶고 `ToTensor` 는 (1, H, W) · 0 ~ 1 float32, `Lambda` 로 원하는 변환, `transform=` 으로 Dataset 에 넘긴다
2. **Dropout**: nn.Sequential 블록 안에 Linear -> ReLU -> Dropout, train 때만 켜진다
3. **다른 image 데이터**: FashionMNIST · CIFAR10 · CIFAR100, color 는 3 channel
4. **Resize**: image 크기를 키운다 (보간), 증폭이 아니다
5. **nn.Conv2d · nn.MaxPool2d**: torch 는 channel 이 앞 `(b, C, H, W)`, 입력 channel 만 넣고 Linear 입력 크기는 직접 계산
6. **nn.Flatten**: `view(x.shape[0], -1)` 과 같은 층, 가중치 없음
7. **torchinfo summary**: `summary(model, input_size)` 로 keras `model.summary()` 처럼 확인
8. **재현성**: DNN 은 SEED 로 같은 결과, GPU Conv 는 실행마다 소수점 차이

---

[⬅️ Day73](Day73.md) · [🏠 전체 목차](../README.md) · [Day76 ➡️](Day76.md)
