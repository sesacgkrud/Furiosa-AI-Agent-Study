# Day62 - PyTorch 입문 (GPU · CUDA 확인 & tensor device · .cuda() · set_default_device & nn.Linear · MSELoss · SGD 선형 회귀 훈련 루프)

**학습 기간:** 2026-11-30

> WSL 에 Miniconda 를 설치하고 `conda create -n torch215 python=3.11` 로 만든 가상환경에 PyTorch 2.15.0 (CUDA 13.2 빌드) 을 설치한 뒤, VS Code 에서 torch 가 import 되는지 확인했다 (test0001). 새로 만든 `Pytorch/` 폴더에서 실습했다.
>
> `torch.cuda` 함수들로 GPU 인식 여부 · 개수 · 이름 · 메모리와 CUDA · cuDNN 버전을 확인했다 (torch01). tensor 는 기본으로 CPU 에 만들어지고 `.cuda()` 로 GPU 로 옮겨 연산하는 것 (torch02), torch 2.x 의 `torch.set_default_device` 로 tensor · 모델을 처음부터 GPU 에 만드는 것 (torch03) 을 확인했다.
>
> keras01 의 선형 회귀 (x = [1,2,3], y = [1,2,3]) 를 PyTorch 로 옮겨, numpy → tensor 변환과 `unsqueeze`, `nn.Linear` · `nn.MSELoss` · `optim.SGD`, `zero_grad` → 순전파 → `backward` → `step` 훈련 루프를 직접 작성했다 (torch04_1).

---

## 🎯 한눈에 보기

| 파일 | 내용 | 결과 |
|---|---|---|
| test0001 | 실행 · torch import 확인 | `Hello World!` · `2.15.0+cu132` |
| torch01 | GPU · CUDA · cuDNN 정보 확인 | RTX 4060 Laptop GPU · 8GB · CUDA 13.2 · cuDNN 92600 |
| torch02 | tensor 장치 확인 · `.cuda()` | `cpu` → `cuda:0` |
| torch03 | `torch.set_default_device(device)` | x · y · hypothesis 모두 `cuda:0` |
| torch04_1 | nn.Linear 선형 회귀 100 epoch | loss 1.47 → 0.0025 |

- 실행 환경 : WSL + Miniconda `torch215` 가상환경 (Python 3.11), torch 2.15.0+cu132, NVIDIA GeForce RTX 4060 Laptop GPU

---

## 📖 핵심 학습 내용

### 1. 설치 확인 (test0001)

```python
print("Hello World!")

import torch
print(torch.__version__)    # 2.15.0+cu132
```

- `+cu132` : CUDA 13.2 용으로 빌드된 torch (CPU 전용 빌드는 `+cpu`)

### 2. GPU · CUDA · cuDNN 확인 (torch01_gpu)

```python
cuda_available = torch.cuda.is_available()          # True
gpu_count = torch.cuda.device_count()               # 1

if cuda_available:
    device = torch.cuda.current_device()            # 0
    print(torch.cuda.get_device_name(device))       # NVIDIA GeForce RTX 4060 Laptop GPU
    print(torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")   # 7.99560546875 GB

print(torch.version.cuda)                           # 13.2
print(torch.backends.cudnn.version())               # 92600
```

| 함수 | 의미 |
|---|---|
| `torch.cuda.is_available()` | CUDA 로 GPU 를 쓸 수 있는지 (False 면 CPU 로만 실행) |
| `torch.cuda.device_count()` | 사용 가능한 GPU 개수 |
| `torch.cuda.current_device()` | 지금 쓰는 GPU 번호 (0 부터) |
| `torch.cuda.get_device_name(번호)` | GPU 이름 |
| `get_device_properties(번호).total_memory` | GPU 메모리 (바이트) → `/ 1024**3` 하면 GB |
| `torch.version.cuda` | torch 가 빌드된 CUDA 버전 |
| `torch.backends.cudnn.version()` | cuDNN 버전, 없으면 None (92600 → 9.26.0) |

- keras 에서는 `tf.config.list_physical_devices('GPU')` 로 확인했다 (Day12 keras35_gpu_test00)
- `get_device_properties(0)` 의 0 대신 위에서 구한 `device` 를 넣어도 된다 (`get_device_properties(device)`)

### 3. tensor 장치 확인 · .cuda() (torch02_device)

```python
# .cuda() 붙이기 전 : CPU 에서 연산
a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])
c = a + b
print(c)            # tensor([5., 7., 9.])
print(c.device)     # cpu

# .cuda() 붙인 후 : GPU 에서 연산
a = torch.tensor([1., 2., 3.]).cuda()
b = torch.tensor([4., 5., 6.]).cuda()
c = a + b
print(c)            # tensor([5., 7., 9.], device='cuda:0')
print(c.device)     # cuda:0
```

- tensor 는 기본으로 CPU 에 만들어진다, `.cuda()` 를 붙이면 GPU 로 복사된다
- GPU tensor 끼리 연산한 결과도 GPU 에 있다, `cuda:0` 의 0 은 0 번째 GPU
- 수정 : 실습 후 코드에 `.cuda()` 붙인 버전만 남아 있어 "붙이기 전" 출력(cpu) 이 나오지 않았다 → 붙이기 전 · 후 코드를 둘 다 두어 주석의 출력과 같게 했다

### 4. torch.set_default_device (torch03_version(2.x))

```python
device = "cuda" if torch.cuda.is_available() else "cpu"

torch.set_default_device(device)    # 아래부터 만드는 tensor · 모델이 device 에 만들어진다

x = torch.tensor([[1.], [2.], [3.]])
y = torch.tensor([[2.], [4.], [6.]])

model = nn.Linear(1, 1)             # y = wx + b
hypothesis = model(x)

print(x.device)             # cuda:0
print(y.device)             # cuda:0
print(hypothesis.device)    # cuda:0
```

- torch 2.x 기능 : tensor 마다 `.cuda()` 를 붙이지 않아도 기본 장치가 GPU 가 된다
- `set_default_device` 줄을 주석 처리하면 세 출력 모두 `cpu`
- 수정 : 줄이 주석 처리된 채로 남아 있어 실행하면 `cpu` 가 나왔다 → 주석을 풀어 출력 주석(`cuda:0`) 과 맞췄다

### 5. PyTorch 선형 회귀 (torch04_1)

```python
x = np.array([1,2,3])
y = np.array([1,2,3])

x = torch.FloatTensor(x).unsqueeze(1)       # 예전 방식, (3,) -> (3, 1)
print(x.shape)                              # torch.Size([3, 1])
y = torch.FloatTensor(y).unsqueeze(1)

# 요즘에는 이렇게 사용한다.
x = torch.tensor(x, dtype=torch.float32)    # x 가 이미 tensor 라서 UserWarning (비교용)
y = torch.tensor(y, dtype=torch.float32)
print(x.size())                             # torch.Size([3, 1])
```

- `nn.Linear` 는 (데이터 개수, 특성 개수) 2 차원을 받는다 → `.unsqueeze(1)` 로 1 번 축에 차원 추가
- `.shape` 와 `.size()` 는 같은 값 (`torch.Size([3, 1])`)
- 두 방식을 비교하려고 FloatTensor 로 만든 x (이미 tensor) 를 `torch.tensor` 에 다시 넣었다 → 결과는 같고 UserWarning (`sourceTensor.detach().clone()` 권장) 이 나온다. numpy 배열을 바로 `torch.tensor(x, dtype=torch.float32)` 로 바꾸면 경고가 없다

```python
model = nn.Linear(1, 1)             # keras Dense(1, input_dim=1), torch 는 (Input, Output) 순서
criterion = nn.MSELoss()            # loss="mse"
optimizer = optim.SGD(model.parameters(), lr=0.01)

def train(model, criterion, optimizer, x, y):
    optimizer.zero_grad()            # 기울기 초기화

    hypothesis = model(x)            # 순전파

    loss = criterion(hypothesis, y)  # ∑(y-hypothesis)^2/n
    loss.backward()                  # 기울기(gradient) 값까지만 계산
    optimizer.step()                 # 가중치 갱신

    return loss.item()               # 여기까지 1 epoch

epochs = 100
for epoch in range(1, epochs+1):
    loss = train(model, criterion, optimizer, x, y)
    print("epoch: {}, loss: {}".format(epoch, loss))
# epoch: 1, loss: 1.470986008644104
# epoch: 100, loss: 0.002534495433792472
```

| keras | PyTorch |
|---|---|
| `Sequential()` + `Dense(1, input_dim=1)` (출력, 입력) | `nn.Linear(1, 1)` (입력, 출력) |
| `loss="mse"` | `criterion = nn.MSELoss()` |
| `optimizer="adam"` | `optim.Adam(model.parameters(), lr=0.01)` / 실습은 `optim.SGD(...)` |
| `model.fit(x, y, epochs=100)` | `train` 함수 (zero_grad → 순전파 → loss → backward → step) + for 문 |

- `model.parameters()` : optimizer 에 갱신할 가중치(w, b) 를 넘긴다
- `loss.item()` : tensor 안의 값을 파이썬 숫자로 꺼낸다
- 시드를 고정하지 않아 실행마다 loss 값이 조금씩 다르다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/test0001.py` | Hello World 출력 · torch import · torch.\_\_version\_\_ 확인 |
| `Pytorch/torch01_gpu.py` | torch.cuda 로 GPU 인식 · 개수 · 이름 · 메모리, CUDA · cuDNN 버전 확인 |
| `Pytorch/torch02_device.py` | tensor 의 .device 확인, .cuda() 전 · 후 CPU / GPU 연산 비교 |
| `Pytorch/torch03_version(2.x).py` | torch.set_default_device 로 tensor · nn.Linear 를 GPU 에 만들기 |
| `Pytorch/torch04_1.py` | numpy → tensor (FloatTensor · torch.tensor dtype · unsqueeze), nn.Linear · MSELoss · SGD 훈련 루프 |
| `docs/Day62.md` | Day62 학습 기록 신규 작성 |
| `docs/Day59.md` | 하단 nav에 Day62 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day62 추가, 파일명 사이 `·` → `,` 로 바꿔 (DayXX) 열 정렬) / 진행도(62일, 78%) 갱신 (수정) |

---

## 💻 핵심 개념

### 장치 (device)

```
torch.cuda.is_available()                    : GPU 사용 가능 여부
tensor.device                                : tensor 가 있는 장치 (cpu / cuda:0)
tensor.cuda()                                : GPU 로 복사
device = "cuda" if torch.cuda.is_available() else "cpu"
torch.set_default_device(device)             : (torch 2.x) 이후 만드는 tensor · 모델의 기본 장치
-> 연산하는 tensor 들은 같은 장치에 있어야 한다
```

### PyTorch 훈련 1 epoch

```
optimizer.zero_grad()      : 기울기 0 으로 초기화 (안 하면 누적)
hypothesis = model(x)      : 순전파 (예측)
loss = criterion(h, y)     : 오차 계산
loss.backward()            : 역전파 (기울기 계산)
optimizer.step()           : 가중치 갱신
-> keras 의 model.fit 이 안에서 하던 일을 직접 적고 for 문으로 epoch 만큼 반복
```

---

## 성과

- conda 가상환경에 PyTorch 를 설치하고 GPU (RTX 4060 Laptop) 를 인식하는 것을 확인했다
- tensor 가 CPU / GPU 중 어디에 있는지 확인하고 `.cuda()` · `set_default_device` 로 GPU 에서 연산했다
- keras 로 만들었던 선형 회귀를 PyTorch 로 옮겨 훈련 루프를 직접 작성하고 loss 가 줄어드는 것을 확인했다
- 실행 결과와 주석이 다른 부분 (torch02 · torch03) 을 찾아 수정했다
- FloatTensor 와 torch.tensor(dtype) 두 방식을 비교하고, tensor 를 torch.tensor 에 다시 넣으면 UserWarning 이 나오는 것을 확인했다

---

## 💡 주요 학습 포인트

1. **torch.cuda.is_available()**: GPU 사용 가능 여부, `device_count` · `get_device_name` · `get_device_properties`
2. **torch.version.cuda · cudnn.version()**: torch 가 쓰는 CUDA · cuDNN 버전
3. **.device · .cuda()**: tensor 는 기본 CPU, `.cuda()` 로 GPU (`cuda:0`)
4. **torch.set_default_device**: torch 2.x, 기본 장치를 GPU 로 바꿔 `.cuda()` 생략
5. **torch.tensor(dtype=torch.float32)**: FloatTensor 대신 쓰는 방식, numpy 배열을 넣는다
6. **unsqueeze(1)**: (3,) → (3, 1), nn.Linear 입력 모양 맞추기
7. **nn.Linear(입력, 출력)**: keras Dense 와 순서가 반대
8. **훈련 루프**: zero_grad → model(x) → criterion → backward → step → loss.item()

---

[⬅️ Day59](Day59.md) · [🏠 전체 목차](../README.md) · [Day63 ➡️](Day63.md)
