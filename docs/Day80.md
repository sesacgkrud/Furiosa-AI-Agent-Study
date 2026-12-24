# Day80 - PyTorch Netflix 주가 예측 (pandas csv → Custom Dataset timesteps 30 · MinMax → nn.LSTM 회귀)

**학습 기간:** 2026-12-24

> Netflix 주가 `train.csv` (2015-12-16 ~ 2019-10-18, 967 일) 를 pandas 로 읽고, Day78 에서 배운 **Custom Dataset** 으로 **30 일씩 잘라서 다음 날 종가 (Close) 를 정답** 으로 만들었다. `__getitem__` 이 꺼낼 때마다 `x[idx : idx+30]` · `y[idx+30]` 을 잘라 주므로 묶음을 미리 만들지 않아도 된다.
>
> x 는 Open · High · Low 3 column 을 **MinMax scaling**, y 는 실제 가격 그대로 두고, Day76 의 **nn.LSTM (input_size=3, hidden_size=64)** 회귀 model 로 훈련했다. torch21 에서 가져온 훈련 · 평가 코드는 **batch `.to(DEVICE)`** 와 **y `reshape(-1, 1)`** 를 추가해서 맞췄고, train 마지막 30 일로 **2019-10-21 Close 를 283.98** 로 예측했다 (r2 0.9971).

---

## 🎯 한눈에 보기

| 단계 | 내용 | 모양 |
|---|---|---|
| data | train.csv 967 일 (Date · Open · High · Low · Volume · Close), 결측치 없음 | (967, 6) |
| x | Open · High · Low → MinMax (column 별 0 ~ 1) | (967, 3) |
| y | Close (83 ~ 419, scaling 안 함) | (967,) |
| Custom_Dataset | timesteps=30, `__len__` = 967 - 30 | 샘플 937 개, x (30, 3) · y () |
| DataLoader | batch_size=32, shuffle=True | batch 30 개, x (32, 30, 3) · y (32,), 마지막 9 개 |
| model | nn.LSTM(3, 64) → x[:, -1, :] → Linear 64 → 16 → 8 → 1 | parameter 18,849 |
| 훈련 | MSELoss · Adam(lr=0.001) · 500 epoch | epoch 500 loss 37.88 |
| 평가 | train_loader 로 평가 (test.csv 에 Close 없음) | 최종 Loss 30.70 · r2 0.9971 |
| 예측 | train 마지막 30 일 (2019-09-09 ~ 2019-10-18) → 2019-10-21 Close | 283.98 |

---

## 📖 핵심 학습 내용

### 1. pandas 로 csv 읽기

```python
path = "./_data/netflix/"
train_csv = pd.read_csv(path + "train.csv")
test_csv = pd.read_csv(path + "test.csv")
print(train_csv)
#            Date  Open  High  Low    Volume  Close
# 0    2015-12-16   120   123  118  13181000    123
# 1    2015-12-17   124   126  122  17284900    123
# ..          ...   ...   ...  ...       ...    ...
# 965  2019-10-17   304   309  288  38258900    293
# 966  2019-10-18   289   291  273  23429900    275
# [967 rows x 6 columns]

print(train_csv.info())                         # 967 행, 결측치 없음, Date 는 str · 나머지 int64
print(train_csv.describe())                     # Close min 83 · max 419 · mean 223.8
```

- test.csv 는 2019-10-21 ~ 2019-11-15 20 일의 Date · Open · High · Low · Volume 만 있고 Close 가 없다 (읽기만 하고 쓰지 않았다)

### 2. 시계열 Custom Dataset (timesteps 30)

```python
class Custom_Dataset(Dataset):
    def __init__(self, df, timesteps=30):
        self.train_csv = df

        self.x = self.train_csv.iloc[:, 1:4].to_numpy(np.float32)  # 1 ~ 3 column = Open · High · Low (Volume 은 뺐다) -> (967, 3)
        self.x = (self.x - np.min(self.x, axis=0)) / \
                 (np.max(self.x, axis=0) - np.min(self.x, axis=0))  # MinMax scaling : column 별 (axis=0) 0 ~ 1

        self.y = self.train_csv['Close'].to_numpy(np.float32)  # 정답 종가 (967,), scaling 하지 않아서 예측도 실제 가격으로 나온다
        self.timesteps = timesteps

    def __len__(self):
        return len(self.x) - self.timesteps     # 967 - 30 = 937 (+1 은 안 한다)
        # +1을 하지 않는 이유 : 마지막 시점의 다음 날을 데이터의 정답으로 사용
        # (idx 가 936 일 때 x 는 936 ~ 965, y 는 966 번째 = 마지막 날 -> 937 이면 y 가 967 번째라 없다)

    def __getitem__(self, idx):
        x = self.x[idx : idx + self.timesteps]  # idx 가 0 이면 0 ~ 29번째 30 일 -> (30, 3)
        y = self.y[idx + self.timesteps]        # 30번째 = 30 일 다음 날의 Close
        return x, y                             # numpy 그대로 돌려준다 -> DataLoader 가 묶으면서 Tensor (cpu) 로 바꾼다

custom_dataset = Custom_Dataset(df=train_csv, timesteps=30)
train_loader = DataLoader(custom_dataset, batch_size=32, shuffle=True)  # 937 / 32 -> batch 30 개 (마지막 9 개)
for batch_idx, (xb, yb) in enumerate(train_loader):
    print("========== 배치 :", batch_idx, "==========")
    print("x :", xb.shape)
    print("y :", yb.shape)
    # ========== 배치 : 0 ==========
    # x : torch.Size([32, 30, 3])
    # y : torch.Size([32])
    # ...
    # ========== 배치 : 29 ==========
    # x : torch.Size([9, 30, 3])
    # y : torch.Size([9])
```

| 부분 | 의미 |
|---|---|
| `iloc[:, 1:4]` | Date(0) 다음 Open · High · Low, Volume · Close 는 x 에서 뺐다 |
| MinMax `axis=0` | column 마다 (x - min) / (max - min) → 0 ~ 1 |
| `__len__` = 967 - 30 | 30 일 묶음 뒤에 다음 날 정답이 있어야 해서 시작 위치는 0 ~ 936 |
| `__getitem__` | Day76 처럼 x · y 묶음을 numpy 로 미리 만들지 않고 꺼낼 때 잘라 준다 |

### 3. LSTM model (torch21 #2 부터 가져와서 수정)

```python
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()

        # model.add(LSTM(64, input_shape=(30, 3)))
        self.lstm_layer1 = nn.LSTM(
            input_size=3,                       # features : Open · High · Low
            hidden_size=64,                     # torch21 의 32 -> 64
            batch_first=True,
        )
        self.fc1 = nn.Linear(64, 16)            # 마지막 timestep 의 hidden 64 개
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.lstm_layer1(x)
        x = x[:, -1, :]                         # (b, 30, 64) -> (b, 64)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)

summary(model, (10, 30, 3))                     # (batch 10, timesteps 30, features 3)
# ├─LSTM: 1-1                              [10, 30, 64]              17,664
# ├─Linear: 1-2                            [10, 16]                  1,040
# ├─Linear: 1-3                            [10, 8]                   136
# ├─Linear: 1-5                            [10, 1]                   9
# Total params: 18,849
```

- LSTM parameter : 4 * (3 * 64 + 64 * 64 + 64 + 64) = 17,664 (gate 4 개), fc1 : 64 * 16 + 16 = 1,040
- torch21 에서 가져온 주석 (keras SimpleRNN input_shape=(3,1), (2, 3, 32) -> (2, 32)) 은 이 data 에 맞게 고쳤다

### 4. 훈련 · 평가 (torch21 에서 가져와서 수정한 부분)

```python
def train(model, criterion, optimizer, loader):
    model.train()
    total_loss = 0

    for x_batch, y_batch in loader:
        x_batch = x_batch.to(DEVICE)            # Dataset 이 numpy 를 돌려줘서 batch 가 cpu 에 있다 -> model 과 같은 GPU 로
        y_batch = y_batch.to(DEVICE).reshape(-1, 1)  # (32,) -> (32, 1) : model 출력 (32, 1) 과 모양을 맞춘다
        # 안 맞추면 MSELoss 가 (32, 1) 과 (32,) 를 broadcast 해서 (32, 32) 로 비교 -> loss 가 틀리게 나온다 (UserWarning)

        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        total_loss += loss.item()

    return total_loss / len(loader)
```

| 문제 | 증상 | 수정 |
|---|---|---|
| batch 가 cpu, model 은 GPU | `RuntimeError: Input and parameter tensors are not at the same device` | train · evaluate 에서 `x_batch.to(DEVICE)` (torch21 은 data 전체를 미리 `.to(DEVICE)`) |
| y (32,) vs 출력 (32, 1) | MSELoss broadcast → (32, 32) 비교 | `y_batch.reshape(-1, 1)` |
| 예측 입력 `[7, 8, 9]` | torch21 data 그대로라 (1, 30, 3) 과 맞지 않음 | train 마지막 30 일로 변경 |

### 5. 평가 · 다음 날 예측

```python
last_loss, y_predict, y_true = evaluate(model, criterion, train_loader)
print('최종 Loss: ', last_loss)  # MSE (가격 단위 제곱), test.csv 에 Close 가 없어서 train_loader 로 평가

r2 = r2_score(y_true.cpu().numpy(), y_predict.cpu().numpy())
print("r2 :", r2)

# train 마지막 30 일 (2019-09-09 ~ 2019-10-18, MinMax 된 Open · High · Low) 로 다음 날 (2019-10-21) Close 예측
x_predict = custom_dataset.x[-30:].reshape(1, 30, 3)  # (30, 3) -> (1, timesteps, features)
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)

with torch.no_grad():
    result = model(x_predict)                   # (1, 1)
print('2019-10-21 Close 예측값 :', result.item())
# epoch: 500, loss: 37.8793880144755
# 최종 Loss:  30.699465974171957
# r2 : 0.9970946311950684
# 2019-10-21 Close 예측값 : 283.9808349609375
```

- loss 는 y (Close 83 ~ 419) 를 scaling 하지 않은 MSE 라 크게 나온다 → 최종 Loss 30.7 = RMSE 약 5.5 달러 차이
- SEED 333 으로 다시 실행해도 같은 값, 500 epoch 실행 시간은 30 초 ~ 1 분 40 초 정도

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch24_netfilx.py` | torch23 베이스 (+ torch21 #2 ~), Netflix train.csv · Custom_Dataset(timesteps=30, MinMax) · DataLoader(32) · nn.LSTM(3, 64) · MSELoss 500 epoch · r2 · 2019-10-21 Close 예측 |
| `docs/Day80.md` | Day80 학습 기록 신규 작성 |
| `docs/Day78.md` | 하단 nav에 Day80 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day80 · _data/netflix · docs/) / 진행도(80일, 100%) 갱신 (수정) |

---

## 💻 핵심 개념

```
pd.read_csv(path)                         csv -> DataFrame
df.iloc[:, 1:4].to_numpy(np.float32)      column 위치로 자르고 numpy float32 로
(x - min) / (max - min), axis=0           column 별 MinMax scaling
__len__ = len(x) - timesteps              시계열 샘플 수 (다음 날 정답이 있어야 해서 +1 안 함)
__getitem__ : x[idx:idx+t], y[idx+t]      꺼낼 때 30 일 묶음 + 다음 날 정답을 잘라 준다
x_batch.to(DEVICE)                        Dataset 이 cpu 로 주면 batch 마다 GPU 로
y_batch.reshape(-1, 1)                    회귀 출력 (N, 1) 과 정답 모양 맞추기
```

### 시계열 Custom Dataset 흐름

```
train.csv (967, 6) ─ iloc[:, 1:4] · MinMax ─> x (967, 3)
                   └ ['Close'] ───────────> y (967,)
dataset[idx] ─> x[idx : idx+30] (30, 3), y[idx+30] ─ DataLoader(32) ─> (32, 30, 3), (32,) ─ LSTM ─> (32, 1)
```

---

## 성과

- 실제 주가 csv 를 pandas 로 읽고 Custom Dataset 으로 30 일 시계열 샘플을 만들었다
- `__len__` 의 -timesteps 와 `__getitem__` 의 index 계산을 마지막 날까지 따져서 확인했다
- torch21 훈련 코드를 가져오면서 생긴 device 에러와 y 모양 문제를 찾아 고쳤다
- LSTM 회귀로 r2 0.9971, 2019-10-21 Close 283.98 을 예측했다

---

## 💡 주요 학습 포인트

1. **시계열 Custom Dataset**: 묶음을 미리 만들지 않고 `__getitem__` 에서 index 로 잘라 준다
2. **`__len__`**: 전체 길이 - timesteps (마지막 묶음 다음 날에도 정답이 있어야 한다)
3. **scaling**: x 는 MinMax, y 를 그대로 두면 예측이 실제 가격으로 나오지만 MSE 가 크게 보인다
4. **device**: Dataset 이 numpy · cpu 로 돌려주면 train · evaluate 에서 batch 마다 `.to(DEVICE)`
5. **회귀 정답 모양**: 출력 (N, 1) 과 y (N,) 를 맞추지 않으면 MSELoss 가 broadcast 로 틀리게 계산한다
6. **코드 가져올 때**: 이전 파일의 예측 입력 · 주석 (shape 등) 이 새 data 에 맞는지 다시 확인한다

---

[⬅️ Day78](Day78.md) · [🏠 전체 목차](../README.md)
