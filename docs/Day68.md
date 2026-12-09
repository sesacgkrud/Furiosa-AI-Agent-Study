# Day68 - PyTorch 다중 분류 (CrossEntropyLoss · argmax: iris) & 랜덤 고정 (seed)

**학습 기간:** 2026-12-08

> 붓꽃 (load_iris) 데이터로 **다중 분류**를 PyTorch 로 했다. 마지막 층 출력을 클래스 개수 3 으로 두고 `nn.CrossEntropyLoss` 로 훈련한 뒤, `torch.argmax` 로 클래스 번호를 골라 **accuracy_score** 로 정확도를 출력했다 (torch12_multiple_00_iris).
>
> 같은 코드에 **랜덤 고정** (`random.seed` · `np.random.seed` · `torch.manual_seed` · `torch.cuda.manual_seed`) 을 넣어 실행할 때마다 같은 결과가 나오게 했다 (torch13_random_fix).

---

## 🎯 한눈에 보기

| 파일 | 내용 | 결과 (실행 예) |
|---|---|---|
| torch12_multiple_00_iris | 붓꽃 다중 분류 (4 컬럼, 3 클래스), CrossEntropyLoss · Adam · argmax · accuracy_score | 5 번 실행 : acc 1.0 네 번, 0.9333 한 번 |
| torch13_random_fix | 위 코드 + SEED = 333 랜덤 고정 | 5 번 실행 모두 loss 7.120389909687219e-06, acc 1.0 |

- test 데이터가 15 개뿐이라 1 개만 틀려도 acc 가 0.9333 (14 / 15) 이 된다

---

## 📖 핵심 학습 내용

### 1. 다중 분류 - 붓꽃 (torch12_multiple_00_iris)

#### 데이터

```python
datasets = load_iris()
x = datasets.data           # (150, 4)
y = datasets.target         # (150,)  0 · 1 · 2

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.9, shuffle=True, random_state=337,
    stratify=y      # train 135 개 (45 개씩), test 15 개 (5 개씩)
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)
x_test = torch.tensor(x_test, dtype=torch.float32).to(DEVICE)
y_train = torch.tensor(y_train, dtype=torch.long).to(DEVICE)
y_test = torch.tensor(y_test, dtype=torch.int64).to(DEVICE)
```

- x 는 float32, **y 는 정수형** (`torch.long` 과 `torch.int64` 는 같은 자료형)
- y 는 1 차원 (N,) 그대로 쓴다 → 원핫 인코딩도 `unsqueeze(1)` 도 하지 않는다

#### 모델 · 손실 함수

```python
model = nn.Sequential(
    nn.Linear(4, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.ReLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 3)        # 클래스 3 개의 점수 (logit), Softmax 없음
).to(DEVICE)

criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
epochs = 200
```

| PyTorch | keras |
|---|---|
| `nn.Linear(16, 3)` (활성화 함수 없음) | `Dense(3, activation='softmax')` |
| `nn.CrossEntropyLoss()` (softmax 포함) | `loss='sparse_categorical_crossentropy'` |
| 정수 y (N,) | 정수 y |

- `nn.CrossEntropyLoss` 안에 softmax 계산이 들어 있어 모델 마지막에 Softmax 를 붙이지 않는다

#### 실습 중 고친 부분 : y 자료형

```python
# RuntimeError: expected target dtype to be Long or Byte, but got Float
# y_train, y_test -> torch.long, torch.int64 로 변경
```

- 이진 분류 (BCELoss) 처럼 y 를 float32 로 만들면 나는 에러 → CrossEntropyLoss 의 y 는 클래스 번호라 정수형이어야 한다

#### 훈련과 평가의 차이

| | 순전파 | 역전파 · 가중치 갱신 |
|---|---|---|
| 훈련 `train` | epoch 마다 1 번 (200 번) | epoch 마다 1 번 (`loss.backward()` · `optimizer.step()`) |
| 평가 `evaluate` | 1 번 | 없음 (`model.eval()` · `torch.no_grad()`) |

#### 예측 : argmax → accuracy_score

```python
y_predict = model(x_test)
print(y_predict[0])         # tensor([ 58.8254,  12.3462, -58.2685], device='cuda:0', grad_fn=<SelectBackward0>)

y_predict = torch.argmax(y_predict, dim=1)
print(y_predict[0])         # tensor(0, device='cuda:0')

y_predict = y_predict.cpu().numpy()
print(y_predict[0])         # 0

y_test = y_test.detach().cpu().numpy()
acc = accuracy_score(y_test, y_predict)
print("acc :", acc)         # acc : 1.0
```

- 모델 출력은 확률이 아니라 logit → 음수나 1 보다 큰 값도 나온다
- `torch.argmax(dim=1)` : 행마다 가장 큰 값의 위치 = 클래스 번호, (15, 3) → (15,)
- argmax 결과는 정수라 기울기 기록이 없다 → `.detach()` 없이 `.cpu().numpy()` 가 된다

### 2. 랜덤 고정 (torch13_random_fix)

```python
import random

########## 랜덤 고정 ##########
SEED = 333
random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)
torch.cuda.manual_seed(SEED)
##############################
```

| 코드 | 고정하는 랜덤 |
|---|---|
| `random.seed` | 파이썬 random 모듈 |
| `np.random.seed` | numpy |
| `torch.manual_seed` | torch (이 파일에서는 `nn.Linear` 가중치 초기값에 영향) |
| `torch.cuda.manual_seed` | GPU (cuda) 에서 만드는 랜덤 |

| 실행 | 최종 loss (고정 안 함) | acc | 최종 loss (SEED = 333) | acc |
|:---:|---|---|---|---|
| 1 | 0.0464 | 0.9333 | 7.1204e-06 | 1.0 |
| 2 | 0.000858 | 1.0 | 7.1204e-06 | 1.0 |
| 3 | 0.0 | 1.0 | 7.1204e-06 | 1.0 |
| 4 | 0.00343 | 1.0 | 7.1204e-06 | 1.0 |
| 5 | 1.4861e-06 | 1.0 | 7.1204e-06 | 1.0 |

- `random_state=337` 은 데이터 나누기만 고정한다 → 가중치 초기값이 달라 결과가 매번 달랐다
- 가중치 초기값은 `nn.Linear` 를 만들 때 정해진다 → **모델을 만들기 전에** 시드를 고정한다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch12_multiple_00_iris.py` | load_iris 다중 분류 (stratify · StandardScaler · 정수 y · CrossEntropyLoss · Adam · argmax · accuracy_score) |
| `Pytorch/torch13_random_fix.py` | torch12_multiple_00_iris 베이스, 파이썬 · numpy · torch · cuda 랜덤 고정 |
| `dataset.txt` | 실습 데이터셋 번호 · 이름 목록 (파일 이름의 번호, 예 : 06 cancer) |
| `docs/Day68.md` | Day68 학습 기록 신규 작성 |
| `docs/Day65.md` | 하단 nav에 Day68 링크 추가 (수정) |
| `README.md` | 학습 일지 (Day66 ~ Day68) / 디렉토리 구조(Pytorch/ Day68) / 진행도(68일, 85%) 갱신 (수정) |

---

## 💻 핵심 개념

### 이진 분류 ↔ 다중 분류

```
                 이진 분류 (cancer)                   다중 분류 (iris)
마지막 층        nn.Linear(.., 1) + nn.Sigmoid()      nn.Linear(.., 3)
손실 함수        nn.BCELoss()                         nn.CrossEntropyLoss() (softmax 포함)
y 자료형         torch.float32                        torch.long (= torch.int64)
y shape          (N, 1)  unsqueeze(1)                 (N,)
예측값 변환      torch.round                          torch.argmax(dim=1)
평가 지표        accuracy_score                       accuracy_score
```

### 랜덤이 들어가는 곳

```
데이터 나누기    train_test_split   -> random_state 로 고정
가중치 초기값    nn.Linear          -> torch.manual_seed 로 고정 (모델 만들기 전)
```

---

## 성과

- CrossEntropyLoss 로 3 클래스 다중 분류 모델을 만들고 accuracy_score 로 정확도를 구했다
- y 가 float 일 때 나는 RuntimeError 를 정수형 (torch.long) 으로 바꿔 해결했다
- logit → argmax → numpy 로 바뀌는 과정을 출력으로 확인했다
- 랜덤을 고정해 5 번 실행해도 loss · acc 가 똑같이 나오는 것을 확인했다

---

## 💡 주요 학습 포인트

1. **다중 분류 출력층**: `nn.Linear(.., 클래스 개수)`, Softmax 는 붙이지 않는다
2. **CrossEntropyLoss**: softmax 포함, `criterion(logit, 정수 y)`
3. **y 자료형 · shape**: `torch.long` (= `torch.int64`), (N,) 그대로
4. **argmax**: `torch.argmax(y_predict, dim=1)` 로 클래스 번호
5. **훈련 · 평가**: 훈련은 순전파 + 역전파 반복, 평가는 순전파 1 번
6. **랜덤 고정**: `random` · `np.random` · `torch` · `torch.cuda` 시드를 모델 만들기 전에 고정

---

[⬅️ Day65](Day65.md) · [🏠 전체 목차](../README.md) · [Day69 ➡️](Day69.md)
