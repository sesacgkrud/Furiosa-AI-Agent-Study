# Day65 - PyTorch train_test_split & 이진 분류 (Sigmoid · BCELoss · accuracy_score: cancer · santander) & 회귀 (MSELoss · r2_score: california · diabetes)

**학습 기간:** 2026-12-03

> Day64 에서 손으로 자른 train / test 를 sklearn **train_test_split** 으로 바꿨다 (torch09_train_test2).
>
> 이어서 sklearn 데이터셋을 PyTorch 로 훈련했다. **이진 분류**는 유방암 (load_breast_cancer) 데이터로 `StandardScaler` → tensor 변환 → 활성화 함수 (`nn.ReLU` · `nn.SiLU`) → 마지막 `nn.Sigmoid` · `nn.BCELoss` · `optim.Adam` 으로 만들고, `torch.round` + **accuracy_score** 로 정확도를 출력했다 (torch10_binary_06_cancer). 같은 코드로 Kaggle 산탄데르 데이터 (pandas `read_csv`) 도 훈련했다 (torch10_binary_07_santander).
>
> **회귀**는 cancer 코드에서 Sigmoid 를 빼고 `nn.MSELoss` · **r2_score** 로 바꿔 캘리포니아 집값 · 당뇨 데이터에 적용했다 (torch11_regression_01_california · 02_diabetes).

---

## 🎯 한눈에 보기

| 파일 | 내용 | 결과 (실행 예) |
|---|---|---|
| torch09_train_test2 | train_test_split (test_size=0.3, random_state=42) 로 나눠 훈련 · 평가 | x_test [9 2 6], test loss 약 0, 11 → 11.0 |
| torch10_binary_06_cancer | 유방암 이진 분류 (30 컬럼), Sigmoid · BCELoss · Adam · accuracy_score | acc 0.9766 (0.96 ~ 0.98) |
| torch10_binary_07_santander | 산탄데르 이진 분류 (200 컬럼, 200,000 행), lr 0.001 · 200 epoch | acc 0.9100 (0.900 ~ 0.910) |
| torch11_regression_01_california | 캘리포니아 집값 회귀 (8 컬럼), MSELoss · r2_score | r2 0.788 (0.79 ~ 0.80) |
| torch11_regression_02_diabetes | 당뇨 회귀 (10 컬럼), 200 epoch | r2 0.459 (0.44 ~ 0.47) |

- 시드를 고정하지 않아 실행마다 loss · acc · r2 가 조금씩 다르다 (train_test_split 은 random_state=42 로 고정)
- 실습 환경 torch215 에 scikit-learn 1.9.1 · pandas 3.1.2 를 설치했다

---

## 📖 핵심 학습 내용

### 1. train_test_split (torch09_train_test2, keras09_train_test3 데이터)

```python
from sklearn.model_selection import train_test_split

x = np.array([1,2,3,4,5,6,7,8,9,10])
y = np.array([1,2,3,4,5,6,7,8,9,10])

x_train, x_test, y_train, y_test = train_test_split(
    x, y,
    # train_size=0.7,
    test_size=0.3,  # 디폴트는 0.25. train_size와 합쳐서 1 이하인 건 문제 없지만 1 초과는 에러남.
    shuffle=True,   # 디폴트는 True
    random_state=42 # 지정 안하면 코드 실행될 때마다 train, test 리스트가 바뀜.
)
print("x_train :", x_train)     # x_train : [ 1  8  3 10  5  4  7]
print("x_test :", x_test)       # x_test : [9 2 6]

x_train = torch.FloatTensor(x_train).unsqueeze(1).to(DEVICE)   # 나눈 다음에 tensor (N, 1) 로
...
x_mean = torch.mean(x_train, dim=0)     # [5.4286]
x_std = torch.std(x_train, dim=0)       # [3.1015]
# 최종 loss : 7.58e-14 / 11의 예측값 : [[10.999999]]
```

| 인자 | 의미 |
|---|---|
| `test_size` / `train_size` | 비율, 디폴트 test 0.25, 합이 1 을 넘으면 에러 |
| `shuffle` | 섞은 뒤 나눈다 (디폴트 True) |
| `random_state` | 섞는 방식 고정 → 매번 같게 나뉜다 |
| 반환 순서 | `x_train, x_test, y_train, y_test` |

- Day64 torch09_train_test1 은 1 ~ 7 / 8 ~ 10 을 손으로 잘라 test 가 뒤쪽 값만 있었다 → 섞어서 앞 · 중간 · 뒤가 고루 들어간다
- train_test_split 은 numpy 를 받으니 **나누기 먼저, tensor 변환 · `.to(DEVICE)` 는 나중**

### 2. 이진 분류 - 유방암 (torch10_binary_06_cancer)

```python
from sklearn.datasets import load_breast_cancer
from sklearn.preprocessing import StandardScaler
from sklearn.metrics import accuracy_score

datasets = load_breast_cancer()
x = datasets.data                       # (569, 30)
y = datasets.target                     # 0 (악성) / 1 (양성)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, shuffle=True, random_state=42,
    stratify=y,                         # 0 / 1 비율대로 나눈다
)

scaler = StandardScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

x_train = torch.tensor(x_train, dtype=torch.float32).to(DEVICE)                 # (398, 30)
y_train = torch.tensor(y_train, dtype=torch.float32).unsqueeze(1).to(DEVICE)    # (398, 1)

model = nn.Sequential(
    nn.Linear(30, 64),
    nn.ReLU(),
    nn.Linear(64, 32),
    nn.ReLU(),
    nn.Linear(32, 32),
    nn.SiLU(),
    nn.Linear(32, 16),
    nn.Linear(16, 1),
    nn.Sigmoid()
).to(DEVICE)

criterion = nn.BCELoss()
optimizer = optim.Adam(model.parameters(), lr=0.01)
```

| PyTorch | keras |
|---|---|
| `nn.ReLU()` · `nn.SiLU()` 를 층 사이에 따로 넣는다 | `Dense(..., activation='relu')` |
| `nn.Sigmoid()` (마지막) | `activation='sigmoid'` → 0 ~ 1 확률 |
| `nn.BCELoss()` | `loss='binary_crossentropy'` |
| `optim.Adam(..., lr=0.01)` | `optimizer='adam'` |
| `torch.tensor(x, dtype=torch.float32)` | (numpy 그대로) |

#### accuracy_score 로 acc 출력

```python
with torch.no_grad():
    y_predict = model(x_test)               # Sigmoid 출력 : 0 ~ 1 확률 (171, 1)
y_predict = torch.round(y_predict)          # 0.5 기준 0 / 1
acc = accuracy_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
print("acc :", acc)
# 최종 loss : 0.15738199651241302
# acc : 0.9766081871345029     <- 171 개 중 167 개
```

- 확률 그대로는 정답 (0 / 1) 과 비교할 수 없어 `torch.round` 로 0 / 1 로 바꾼다
- `accuracy_score` 는 sklearn 함수라 numpy 를 받는다 → GPU tensor 를 `.cpu().numpy()`

#### 실습 중 고친 부분 : BCELoss 인자 순서

```python
# loss2 = criterion(y, y_predict)
loss2 = criterion(y_predict, y)     # (예측값, 정답)
```

- MSE 는 순서를 바꿔도 값이 같지만 BCELoss 는 다르다 → 바꿔 넣으면 정답 0 / 1 에 log 를 해서 log(0) 이 -100 으로 잘려 loss 가 커진다 (실행 예 2.92 → 0.16 ~ 0.80)

### 3. 이진 분류 - 산탄데르 (torch10_binary_07_santander)

```python
import pandas as pd

path = '/mnt/c/furiosa_study/_data/kaggle_santander/'
train_csv = pd.read_csv(path + 'train.csv', index_col=0)   # (200000, 201)

x = train_csv.drop(['target'], axis=1)      # (200000, 200)
y = train_csv['target']                     # 0 : 179902 / 1 : 20098

y_train = torch.tensor(y_train.values, dtype=torch.float32).unsqueeze(1).to(DEVICE)    # Series -> .values

nn.Linear(200, 64),
# optimizer = optim.Adam(model.parameters(), lr=0.01)
optimizer = optim.Adam(model.parameters(), lr=0.001)
# epochs = 500
epochs = 200
# 최종 loss : 0.2435910999774933 / acc : 0.9099666666666667
```

- target 이 약 9 : 1 → 전부 0 으로 찍어도 acc 약 0.90 → **0.90 보다 높아야 의미가 있다**
- cancer 설정 (lr=0.01, 500 epoch) 그대로는 과적합 : train loss 0.09 ~ 0.14, test loss 1.2 ~ 2.4, acc 0.88 ~ 0.89

| lr=0.001 | acc (2 번 실행) |
|---|---|
| 100 epoch | 0.8995 |
| 200 epoch | 0.909 |
| 300 epoch | 0.908 |

- 경로는 WSL 에서 보이는 C 드라이브 경로 `/mnt/c/...` (keras 코드의 `c:/furiosa_study/...` 와 같은 폴더)

### 4. 회귀 - 캘리포니아 집값 · 당뇨 (torch11_regression_01_california · 02_diabetes)

```python
from sklearn.datasets import fetch_california_housing     # / load_diabetes
from sklearn.metrics import r2_score

datasets = fetch_california_housing()   # (20640, 8) / load_diabetes() (442, 10)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, test_size=0.3, shuffle=True, random_state=42,   # stratify 없음
)

model = nn.Sequential(
    nn.Linear(8, 64),       # diabetes 는 nn.Linear(10, 64)
    ...
    nn.Linear(16, 1),       # Sigmoid 없음
).to(DEVICE)

criterion = nn.MSELoss()

with torch.no_grad():
    y_predict = model(x_test)
r2 = r2_score(y_test.cpu().numpy(), y_predict.cpu().numpy())
```

| 이진 분류 (cancer) | 회귀 (california · diabetes) |
|---|---|
| `stratify=y` | 뺀다 (y 가 연속된 숫자라 비율을 맞출 수 없다, 넣으면 ValueError) |
| 마지막 `nn.Sigmoid()` | 뺀다 → 숫자 그대로 출력 (keras `activation='linear'`) |
| `nn.BCELoss()` | `nn.MSELoss()` |
| `torch.round` + `accuracy_score` | `r2_score` (반올림 없음) |

| 파일 | 최종 loss (MSE) | r2 |
|---|---|---|
| california (500 epoch) | 0.278 | 0.788 (0.79 ~ 0.80) |
| diabetes (200 epoch) | 2918.6 | 0.459 (0.44 ~ 0.47) |

- r2 (결정계수) : 1 에 가까울수록 잘 맞힌 것. loss 는 y 단위에 따라 크기가 달라 데이터끼리 비교가 어렵지만 r2 는 비교된다
- diabetes 를 california 처럼 500 epoch 훈련하면 과적합 (test loss 5000 ~ 5700, r2 -0.06 ~ 0.07) → 훈련 데이터가 309 개뿐이라 금방 외운다

| diabetes lr=0.01 | r2 |
|---|---|
| 50 epoch | 0.38 ~ 0.40 |
| 100 epoch | 0.43 ~ 0.46 |
| 200 epoch | 0.44 ~ 0.47 |
| 500 epoch | 0 근처 |

- lr=0.001 로 낮춰도 0.42 ~ 0.46 → keras12_R2_RMSE_03_diabetes 의 0.46 과 비슷 (데이터가 적고 특성이 약하다)
- `fetch_california_housing` 은 처음 실행할 때 인터넷에서 내려받아 `~/scikit_learn_data` 에 저장한다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch09_train_test2.py` | torch09_train_test1 베이스, train_test_split 으로 train / test 분리 후 훈련 · 평가 · 11 예측 |
| `Pytorch/torch10_binary_06_cancer.py` | torch09_train_test2 베이스, load_breast_cancer 이진 분류 (stratify · StandardScaler · ReLU · SiLU · Sigmoid · BCELoss · Adam · accuracy_score) |
| `Pytorch/torch10_binary_07_santander.py` | torch10_binary_06_cancer 베이스, 산탄데르 train.csv (pandas) 이진 분류, lr 0.001 · 200 epoch |
| `Pytorch/torch11_regression_01_california.py` | torch10_binary_06_cancer 베이스, fetch_california_housing 회귀 (MSELoss · r2_score) |
| `Pytorch/torch11_regression_02_diabetes.py` | torch10_binary_06_cancer 베이스, load_diabetes 회귀, 200 epoch |
| `docs/Day65.md` | Day65 학습 기록 신규 작성 |
| `docs/Day64.md` | 하단 nav에 Day65 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day65) / 진행도(65일, 81%) 갱신 (수정) |

---

## 💻 핵심 개념

### keras ↔ PyTorch (분류 · 회귀)

```
                 이진 분류                            회귀
마지막 층        nn.Linear(.., 1) + nn.Sigmoid()      nn.Linear(.., 1)
손실 함수        nn.BCELoss()                         nn.MSELoss()
평가 지표        torch.round -> accuracy_score        r2_score
train_test_split stratify=y                           stratify 없음
```

### sklearn 데이터 → PyTorch tensor 순서

```
train_test_split (numpy / pandas)
-> StandardScaler : fit_transform(x_train), transform(x_test)
-> torch.tensor(..., dtype=torch.float32).to(DEVICE)   (y 는 .unsqueeze(1) 로 (N, 1), pandas Series 는 .values)
-> 훈련 · 평가
-> sklearn 지표에 넣을 때 .cpu().numpy()
```

---

## 성과

- train_test_split 으로 데이터를 섞어 나누고 PyTorch 로 훈련 · 평가했다
- Sigmoid · BCELoss · Adam 으로 이진 분류 모델을 만들고 accuracy_score 로 정확도를 구했다
- BCELoss 의 (예측값, 정답) 인자 순서가 결과에 영향을 준다는 것을 확인했다
- 클래스가 9 : 1 로 치우친 산탄데르에서 acc 0.90 기준선과 과적합을 확인하고 lr · epoch 을 조절했다
- 분류 코드를 회귀 (MSELoss · r2_score) 로 바꿔 캘리포니아 · 당뇨 데이터에 적용했다

---

## 💡 주요 학습 포인트

1. **train_test_split**: `test_size` · `shuffle` · `random_state` · `stratify`, 반환 순서 x_train, x_test, y_train, y_test
2. **나누기 → 스케일링 → tensor**: StandardScaler 는 x_train 으로 fit, tensor 변환은 그 다음
3. **이진 분류**: 마지막 `nn.Sigmoid()` + `nn.BCELoss()`
4. **BCELoss 인자 순서**: `criterion(예측값, 정답)`
5. **accuracy_score**: `torch.round` 로 0 / 1 → `.cpu().numpy()` 로 넣는다
6. **활성화 함수**: `nn.ReLU()` · `nn.SiLU()` 를 층 사이에 넣는다
7. **회귀**: Sigmoid 없이 `nn.MSELoss()`, 평가는 `r2_score`
8. **과적합**: 데이터가 적거나 치우치면 lr · epoch 을 줄인다

---

[⬅️ Day64](Day64.md) · [🏠 전체 목차](../README.md) · [Day68 ➡️](Day68.md)
