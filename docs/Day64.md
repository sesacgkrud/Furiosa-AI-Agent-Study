# Day64 - PyTorch Standard Scaling 직접 구현 & torch.no_grad 확인 & nn.Sequential 깊은 모델 & 다중 입력 · 다중 출력 (MLP) & train / test 분리

**학습 기간:** 2026-12-02

> Day63 의 GPU 선형 회귀 (torch04_2_gpu) 에 **Standard Scaling** 을 `torch.mean` · `torch.std` 로 직접 적용하고 (torch05_scale), `with torch.no_grad()` 안과 밖에서 같은 계산을 해서 `grad_fn` 이 사라지는 것을 확인했다 (torch06_no_grad).
>
> `nn.Linear(1, 1)` 한 층 모델을 `nn.Sequential` 로 5 층 쌓은 깊은 모델로 바꾸고 (torch07_deep), keras08 데이터로 **다중 입력 (3 → 1)** · **다중 입력 · 다중 출력 (3 → 2)** · **단일 입력 · 다중 출력 (1 → 3)** 모델을 PyTorch 로 만들었다 (torch08_mlp1 · torch08_mlp2 · torch09_mlp3). 마지막으로 keras09 데이터로 **train / test 를 나눠** 훈련은 train, 평가는 test 로 했다 (torch09_train_test1).

---

## 🎯 한눈에 보기

| 파일 | 내용 | 결과 (실행 예) |
|---|---|---|
| torch05_scale | x 에 Standard Scaling `(x - mean) / std`, lr 0.01 → 0.1 | 4 → 3.3310 (lr=0.01) / 4 → 3.9999 (lr=0.1) |
| torch06_no_grad | `no_grad` 밖 / 안에서 `x * w + b` 계산 비교 | `tensor(7., grad_fn=<AddBackward0>)` / `tensor(7.)` |
| torch07_deep | `nn.Sequential` 로 `Linear` 5 층 | 4 → 4.0 |
| torch08_mlp1 | x (10, 3) → y (10,) 다중 입력, 컬럼별 스케일링 `dim=0` | [10, 1.3, 0] → 10.0000 |
| torch08_mlp2 | x (10, 3) → y (10, 2) 다중 입력 · 다중 출력 | [10, 31, 211] → [11.0, 0.0] |
| torch09_mlp3 | x (10,) → y (10, 3) 단일 입력 · 다중 출력, 예측값 numpy 로 꺼내기 | 10 → [11, 0, -1] |
| torch09_train_test1 | train (1~7) 으로 훈련 · test (8~10) 로 평가 | test loss 약 0, 11 → 10.999999 |

- 시드를 고정하지 않아 실행마다 loss · 예측값이 조금씩 다르다

---

## 📖 핵심 학습 내용

### 1. Standard Scaling 직접 구현 (torch05_scale)

```python
#################### Standard Scaling ####################
x_mean = torch.mean(x)          # 2.0 (훈련 데이터 x 의 평균)
x_std = torch.std(x)            # 1.0 (훈련 데이터 x 의 표준편차, n - 1 로 나눔)
x = (x - x_mean) / x_std        # [[-1.], [0.], [1.]]
##########################################################

# optimizer = optim.SGD(model.parameters(), lr=0.01)    # 스케일링 후 lr=0.01 은 100 epoch 로 부족
optimizer = optim.SGD(model.parameters(), lr=0.1)       # 스케일링한 데이터는 lr 을 키워도 안정적

result = model((torch.Tensor([[4]]).to(DEVICE) - x_mean) / x_std)  # (4 - 2) / 1 = 2 로 바꿔서 넣는다
```

| 항목 | 내용 |
|---|---|
| Standard Scaling | `(x - 평균) / 표준편차` → 평균 0, 표준편차 1 |
| 스케일링 규칙 | 평균 · 표준편차는 **훈련 x 로 한 번만** 구하고, 예측할 새 데이터도 같은 `x_mean` · `x_std` 로 바꾼다 (sklearn `fit` → `transform`) |
| y | 스케일링하지 않았다 → 예측값이 원래 단위로 나온다 |
| `torch.std` | 기본은 n - 1 로 나눈다. sklearn StandardScaler 는 n → 같게 하려면 `torch.std(x, correction=0)` |

| lr | 최종 loss | 4 예측 |
|---|---|---|
| 0.01 (수정 전) | 0.0708 | 3.3310 |
| 0.1 (수정 후) | 9.59e-14 | 3.9999995 |

- 스케일링으로 x 가 [-1, 0, 1] 로 작아져 lr=0.01 로는 100 epoch 안에 다 가지 못했다 → 값의 범위가 일정해져서 lr 을 키워도 발산하지 않는다

### 2. torch.no_grad 확인 (torch06_no_grad)

```python
x = torch.tensor(2.0)
w = torch.tensor(3.0, requires_grad=True)
b = torch.tensor(1.0, requires_grad=True)

y1 = x * w + b
print(y1)   # tensor(7., grad_fn=<AddBackward0>)

with torch.no_grad():
    y2 = x * w + b
print(y2)   # tensor(7.)
```

- `requires_grad=True` : 이 값으로 한 계산을 기록해 기울기를 구할 수 있게 한다
- no_grad 밖 : 계산 기록이 남아 `grad_fn=<AddBackward0>` (마지막 연산이 덧셈) 이 붙는다
- no_grad 안 : 기록을 남기지 않아 `grad_fn` 이 없다, 값은 둘 다 7 로 같다 → 결과값이 아니라 **기울기 기록만** 끈다
- Day63 `evaluate` 함수에서 평가를 `no_grad` 안에서 한 이유 : backward 를 하지 않으니 기록이 필요 없다 (메모리 절약 · 빠름)

### 3. nn.Sequential 깊은 모델 (torch07_deep)

```python
# model = nn.Linear(1, 1).to(DEVICE)
model = nn.Sequential(
    nn.Linear(1, 5),
    nn.Linear(5, 4),
    nn.Linear(4, 3),
    nn.Linear(3, 2),
    nn.Linear(2, 1),
).to(DEVICE)
# 최종 loss : 0.0 / 4의 예측값 : 4.0
```

- `nn.Sequential(층1, 층2, ...)` : 넣은 순서대로 층을 연결한다 (keras `Sequential` + `Dense` 여러 개)
- 앞 층의 출력 수 = 다음 층의 입력 수 → keras 처럼 자동으로 맞춰 주지 않아 직접 적는다
- `.to(DEVICE)` 는 Sequential 전체에 한 번만 붙이면 모든 층이 GPU 로 간다

### 4. 다중 입력 3 → 출력 1 (torch08_mlp1, keras08_mlp2_1 데이터)

```python
x = np.array([[1,2,3,4,5,6,7,8,9,10],
              [1, 1.1, 1.2, 1.3, 1.4, 1.5, 1.6, 1.5, 1.4, 1.3],
              [9,8,7,6,5,4,3,2,1,0]])
y = np.array([1,2,3,4,5,6,7,8,9,10])
x = x.T                                 # (3, 10) -> (10, 3)

x = torch.FloatTensor(x).to(DEVICE)     # 이미 2 차원이라 unsqueeze(1) 를 뺀다
x_mean = torch.mean(x, dim=0)           # 컬럼별 평균      [5.5000, 1.3300, 4.5000]
x_std = torch.std(x, dim=0)             # 컬럼별 표준편차  [3.0277, 0.1889, 3.0277]

nn.Linear(3, 5),                        # 첫 층 입력 3 (keras input_dim=3)
optimizer = optim.SGD(model.parameters(), lr=0.01)   # lr=0.1 은 발산 (nan)
epochs = 500

result = model((torch.Tensor([[10, 1.3, 0]]).to(DEVICE) - x_mean) / x_std)
# 최종 loss : 1.14e-13 / [10, 1.3, 0]의 예측값 : 9.999999046325684
```

| 실습 중 만난 문제 | 원인 | 해결 |
|---|---|---|
| `mat1 and mat2 shapes cannot be multiplied (3x10 and 1x5)` | x 가 (3, 10) 이고 첫 층 입력이 1 | `.T` 로 (10, 3), unsqueeze 제거, `nn.Linear(3, 5)` |
| loss 가 nan | lr=0.1 이 커서 발산 (5 번 실행 : 0.1 → 모두 nan, 0.05 → 들쭉날쭉, 0.01 → 약 10) | lr=0.01, epochs 500 |

- `dim=0` 을 빼면 30 개 값 전체의 평균 · 표준편차 하나로 스케일링 → 범위가 다른 컬럼이 각각 표준화되지 않는다
- `(10, 3) - (3,)` : 브로드캐스팅으로 컬럼마다 자기 평균 · 표준편차로 계산된다

### 5. 다중 입력 3 → 다중 출력 2 (torch08_mlp2, keras08_mlp3_1 데이터)

```python
x = np.array([range(10), range(21,31), range(201,211)]).T
y = np.array([[1,2,3,4,5,6,7,8,9,10],
              [10,9,8,7,6,5,4,3,2,1,]]).transpose()          # (10, 2)

y = torch.FloatTensor(y).to(DEVICE)                          # [수정 1] unsqueeze(1) 제거
nn.Linear(2, 2),                                             # [수정 2] 마지막 층 출력 2
result = model((torch.Tensor([[10, 31, 211]]).to(DEVICE) - x_mean) / x_std)   # [수정 3]
print("[10, 31, 211]의 예측값 :", result.tolist())           # [수정 4] .item() -> .tolist()
# [10, 31, 211]의 예측값 : [[11.0, -5.364418029785156e-07]]
```

| 수정 | 이유 |
|---|---|
| 1. y unsqueeze 제거 | (10, 1, 2) 3 차원이 되어 MSELoss 가 `UserWarning: Using a target size ... different to the input size` → 브로드캐스팅으로 잘못 계산, loss 8.25 에서 멈춤 |
| 2. `nn.Linear(2, 2)` | y 컬럼 2 개 (keras 마지막 `Dense(2)`) |
| 3. `[[10, 31, 211]]` | 바뀐 x 에 맞춘 예측 데이터, 같은 `x_mean` · `x_std` 로 스케일링 |
| 4. `.tolist()` | `.item()` 은 값이 1 개인 tensor 에서만 쓸 수 있다 → 여러 개는 파이썬 리스트로 |

### 6. 단일 입력 1 → 다중 출력 3 & 예측값 numpy 로 꺼내기 (torch09_mlp3, keras08_mlp4 데이터)

```python
x = np.array(range(10))                                     # (10,)
y = np.array([[1,2,3,4,5,6,7,8,9,10],
              [10,9,8,7,6,5,4,3,2,1,],
              [9,8,7,6,5,4,3,2,1,0]]).transpose()           # (10, 3)

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)            # (10, 1)
y = torch.FloatTensor(y).to(DEVICE)                         # 이미 (10, 3)
nn.Linear(1, 5), ... nn.Linear(2, 3),

# 방법 1
with torch.no_grad():
    result = model((torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std)
print("10의 예측값 :", result.cpu().numpy())
# 방법 2
# result = model((torch.Tensor([[10]]).to(DEVICE) - x_mean) / x_std)
# print("10의 예측값 :", result.detach().cpu().numpy())

# 10의 예측값 : [[ 1.0999998e+01  3.8743019e-07 -1.0000002e+00]]
```

| GPU 예측 결과에 바로 `.numpy()` 하면 | 이유 |
|---|---|
| `TypeError: can't convert cuda:0 device type tensor to numpy` | numpy 는 CPU 메모리만 쓴다 → `.cpu()` |
| `RuntimeError: Can't call numpy() on Tensor that requires grad` | 기울기 기록이 있는 tensor → `no_grad` 안에서 예측하거나 `.detach()` |

- 방법 1 : `with torch.no_grad():` 안에서 예측 → 처음부터 기록이 없다 → `.cpu().numpy()` (사용)
- 방법 2 : `.detach().cpu().numpy()` → `.cpu` 뒤 괄호를 빼면 `AttributeError` (`.cpu()` 는 함수)

### 7. train / test 분리 (torch09_train_test1, keras09_train_test1 데이터)

```python
x_train = np.array([1,2,3,4,5,6,7])
y_train = np.array([1,2,3,4,5,6,7])
x_test = np.array([8,9,10])
y_test = np.array([8,9,10])

x_mean = torch.mean(x_train, dim=0)     # [4.0000]  x_train 으로만 구한다
x_std = torch.std(x_train, dim=0)       # [2.1602]
x_train = (x_train - x_mean) / x_std
x_test = (x_test - x_mean) / x_std      # x_train 의 평균 · 표준편차로 바꾼다

loss = train(model, criterion, optimizer, x_train, y_train)     # 훈련은 train
last_loss = evaluate(model, criterion, x_test, y_test)          # 평가는 test

# 최종 loss : 3.03e-13 / 11의 예측값 : [[10.999999]]
```

- 훈련에 쓴 데이터로 평가하면 외운 답을 다시 맞히는 셈 → 한 번도 안 본 test 로 평가한다
- x_test 까지 포함해 평균 · 표준편차를 구하면 test 정보가 훈련에 새는 **데이터 누수** (Day09 MinMaxScaler `fit` / `transform` 과 같은 규칙)
- 훈련 범위 (1~7) 밖의 8~10 · 11 도 잘 맞혔다 (선형 데이터라서)

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch05_scale.py` | torch04_2_gpu 베이스, torch.mean · torch.std 로 Standard Scaling, lr 0.01 → 0.1 비교 |
| `Pytorch/torch06_no_grad.py` | requires_grad · with torch.no_grad() 안 / 밖 grad_fn 비교 |
| `Pytorch/torch07_deep.py` | torch05_scale 베이스, nn.Sequential 로 Linear 5 층 깊은 모델 |
| `Pytorch/torch08_mlp1.py` | torch07_deep 베이스, 다중 입력 (10, 3) → 1, .T · dim=0 컬럼별 스케일링 · lr 0.01 · epochs 500 |
| `Pytorch/torch08_mlp2.py` | torch08_mlp1 베이스, 다중 입력 · 다중 출력 (10, 3) → (10, 2), .tolist() |
| `Pytorch/torch09_mlp3.py` | torch08_mlp2 베이스, 단일 입력 · 다중 출력 (10, 1) → (10, 3), no_grad + .cpu().numpy() / .detach() |
| `Pytorch/torch09_train_test1.py` | torch09_mlp3 베이스, train / test 분리 훈련 · 평가, train 기준 스케일링 |
| `docs/Day64.md` | Day64 학습 기록 신규 작성 |
| `docs/Day63.md` | 하단 nav에 Day64 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day64) / 진행도(64일, 80%) 갱신 (수정) |

---

## 💻 핵심 개념

### 모양 (shape) 맞추기

```
x 가 1 차원 (N,)      -> unsqueeze(1) 로 (N, 1)
x 가 이미 2 차원      -> 그대로 (unsqueeze 하면 3 차원이 되어 에러 · 경고)
x 가 (컬럼, N) 모양   -> .T 로 (N, 컬럼)
첫 층 nn.Linear(입력 컬럼 수, ...) / 마지막 층 nn.Linear(..., 출력 컬럼 수)
예측 데이터도 2 차원 : [[4]] (1, 1) / [[10, 1.3, 0]] (1, 3)
```

### keras ↔ PyTorch

```
keras                               PyTorch
StandardScaler fit / transform      x_mean = torch.mean(x_train, dim=0), x_std = torch.std(x_train, dim=0)
                                    (x - x_mean) / x_std
Sequential([Dense, Dense, ...])     nn.Sequential(nn.Linear(입력, 출력), ...)
input_dim=3 / 마지막 Dense(2)       nn.Linear(3, ...) / nn.Linear(..., 2)
model.predict(x).numpy 배열         with torch.no_grad(): model(x) -> .cpu().numpy()
```

### 예측값 꺼내기

```
.item()                  값 1 개 -> 파이썬 숫자
.tolist()                여러 개 -> 파이썬 리스트
.cpu().numpy()           no_grad 안에서 만든 tensor -> numpy
.detach().cpu().numpy()  기울기 기록이 있는 tensor -> numpy
```

---

## 성과

- Standard Scaling 을 직접 구현하고, 훈련 데이터 기준으로 새 데이터 · test 데이터를 같은 값으로 바꾸는 규칙을 적용했다
- 스케일링 후 lr 을 바꿔 예측이 3.33 → 4.0 으로 좋아지는 것과, 층이 깊어지면 lr=0.1 이 발산하는 것을 확인했다
- no_grad 가 결과값은 그대로 두고 기울기 기록만 끈다는 것을 grad_fn 으로 확인했다
- nn.Sequential 로 다중 입력 · 다중 출력 모델을 만들고 shape 에러 · MSELoss 경고를 고쳤다
- GPU 예측 결과를 numpy 로 꺼내는 두 가지 방법을 익혔다
- train / test 를 나눠 훈련 · 평가했다

---

## 💡 주요 학습 포인트

1. **Standard Scaling**: `(x - torch.mean(x, dim=0)) / torch.std(x, dim=0)`, 컬럼별은 `dim=0`
2. **스케일링 기준**: 훈련 데이터로만 평균 · 표준편차를 구하고 test · 예측 데이터에 같은 값 적용 (데이터 누수 방지)
3. **learning rate**: 스케일링 후 lr 을 키울 수 있지만, 층이 깊고 y 가 크면 너무 큰 lr 은 nan
4. **torch.no_grad**: grad_fn (기울기 기록) 만 끄고 값은 그대로
5. **nn.Sequential**: 층 연결, 앞 층 출력 수 = 다음 층 입력 수
6. **shape**: `.T` · `unsqueeze(1)` 로 (데이터 수, 컬럼 수) 맞추기, y 모양이 다르면 MSELoss 경고
7. **.item() / .tolist() / .cpu().numpy() / .detach()**: 예측값 꺼내기
8. **train / test 분리**: 훈련은 train, 평가는 test

---

[⬅️ Day63](Day63.md) · [🏠 전체 목차](../README.md) · [Day65 ➡️](Day65.md)
