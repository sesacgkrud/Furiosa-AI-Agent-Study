# Day72 - PyTorch TensorDataset · DataLoader batch 훈련 (cancer · iris · california · wine)

**학습 기간:** 2026-12-14

> 지금까지는 train 데이터를 한 번에 model 에 넣어서 epoch 1 번에 가중치를 1 번만 갱신했다. 오늘은 **`TensorDataset`** 으로 x 와 y 를 하나의 데이터셋으로 묶고, **`DataLoader(batch_size=100, shuffle=True)`** 로 batch 단위로 나눠서 훈련했다 (torch15_DataLoader06_cancer).
>
> DataLoader 는 인덱스로 꺼낼 수 없는 **반복 가능한 객체 (iterable)** 라 `for x_batch, y_batch in loader` 나 `iter()` · `next()` 로 꺼낸다. train 함수는 batch 마다 `zero_grad → backward → step` 을 반복하고 **batch loss 평균**을 반환하고, evaluate 함수는 batch 별 예측 · 정답을 리스트에 모아 **`torch.cat(dim=0)`** 으로 이어 붙여 반환한다.
>
> 같은 batch 훈련 코드를 다중 분류 (iris · wine) 와 회귀 (california) 에도 썼다 (torch15_DataLoader00 · 01 · 08). california 는 epoch 1 번에 186 번 갱신하게 되어 torch14 (r2 0.684) 보다 좋은 **r2 0.793** 이 나왔다.

---

## 🎯 한눈에 보기

| 코드 | 결과 | 의미 |
|---|---|---|
| `TensorDataset(x_train, y_train)` | `<TensorDataset object>` | x 와 y 를 하나로 묶는다 |
| `len(train_set)` | 512 | 데이터 개수 |
| `train_set[0]` | `(tensor([-0.6325, ...]), tensor([1.]))` | (x, y) 튜플 → `train_set[0][0]` 은 x, `train_set[0][1]` 은 y |
| `DataLoader(train_set, batch_size=100, shuffle=True)` | `<DataLoader object>` | batch 단위로 꺼내 주는 iterable |
| `len(train_loader)` | 6 | batch 개수 (100, 100, 100, 100, 100, 12 개) |
| `train_loader[0]` | `TypeError: 'DataLoader' object is not subscriptable` | 인덱스로 꺼낼 수 없다 → for 문 · `next(iter(loader))` |

| 파일 | 문제 | 모델 · 손실 함수 | train batch 수 | 결과 (SEED = 333, 다시 실행해도 같음) |
|---|---|---|:---:|---|
| torch15_DataLoader06_cancer | 이진 분류 (30 컬럼) | `Model(30, 1)` + Sigmoid · BCELoss | 6 | acc 0.965 (57 개 중 55 개), test loss 2.013 |
| torch15_DataLoader00_iris | 다중 분류 (4 컬럼, 3 클래스) | `Model(4, 3)` · CrossEntropyLoss | 2 | acc 1.0 (15 개 모두) |
| torch15_DataLoader01_california | 회귀 (8 컬럼) | `Model(8, 1)` · MSELoss | 186 | r2 0.793 (torch14 는 0.684) |
| torch15_DataLoader08_wine | 다중 분류 (13 컬럼, 3 클래스) | `Model(13, 3)` · CrossEntropyLoss | 2 | acc 1.0 (18 개 모두) |

---

## 📖 핵심 학습 내용

### 1. TensorDataset 으로 x · y 합치기 (torch15_DataLoader06_cancer)

torch14_class06_cancer 와 같은 데이터 (train 512 개 / test 57 개) 를 Tensor 로 바꾼 다음 묶었다.

```python
from torch.utils.data import TensorDataset # x, y 합치기
from torch.utils.data import DataLoader # batch 정의

# 1) x 와 y 를 합친다
train_set = TensorDataset(x_train, y_train)
test_set = TensorDataset(x_test, y_test)

print(train_set)        # <torch.utils.data.dataset.TensorDataset object at 0x7a049817ef50>
print(type(train_set))  # <class 'torch.utils.data.dataset.TensorDataset'>
print(len(train_set))   # 512
print(train_set[0])     # (tensor([-0.6325, -0.2354, ...], device='cuda:0'), tensor([1.], device='cuda:0'))
print(train_set[0][0])  # 첫 번째 데이터의 x : 30 개 값
print(train_set[0][1])  # 첫 번째 데이터의 y : tensor([1.], device='cuda:0')
```

- 인덱스 하나로 x 와 y 가 함께 나와서 batch 로 나눌 때 짝이 어긋나지 않는다
- 이미 `.to(DEVICE)` 한 Tensor 를 묶어서 안의 값도 `device='cuda:0'`

### 2. DataLoader 로 batch 나누기

```python
# 2) batch 를 정의한다
train_loader = DataLoader(train_set, batch_size=100, shuffle=True)
test_loader = DataLoader(test_set, batch_size=100, shuffle=False)

print(len(train_loader))  # 6 (512 / 100 -> 100, 100, 100, 100, 100, 12 개)

# print(train_loader[0]) # TypeError: 'DataLoader' object is not subscriptable
```

- `batch_size=100` : 100 개씩 꺼내고, 나누어떨어지지 않으면 마지막 batch 는 남은 개수 (12 개)
- `shuffle=True` : epoch 마다 섞은 다음 batch 로 나눈다, test 는 순서 그대로 `shuffle=False`
- 반복 가능한 객체 (iterable) 라 인덱스로 꺼낼 수 없고 아래처럼 꺼낸다 (코드에서는 `"""` 로 묶어 두었다)

```python
for aaa in train_loader:     # for 문으로 batch 하나씩
    print(aaa)
    break

bbb = iter(train_loader)     # 이터레이터 생성
# aaa = bbb.next()           # 예전 방식, 지금은 내장 함수 next() 사용
aaa = next(bbb)              # 다음 batch 하나
```

### 3. batch 단위 train 함수

```python
def train(model, criterion, optimizer, loader):
    # model.train()
    total_loss = 0

    for x_batch, y_batch in loader:      # batch 6 개를 차례대로 꺼낸다
        optimizer.zero_grad()            # 기울기는 누적되므로 batch 마다 초기화
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()                 # 가중치 갱신 -> epoch 1 번에 6 번 갱신
        total_loss += loss.item()

    return total_loss / len(loader)      # batch loss 의 평균

epochs = 200
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    print("epoch: {}, loss: {}".format(epoch, loss))
```

| | torch14 (batch 없음) | torch15 (DataLoader) |
|---|---|---|
| train 인자 | `x, y` 전체 | `loader` |
| epoch 1 번 갱신 횟수 | 1 번 | `len(loader)` 번 (cancer 6 번) |
| 반환 loss | 전체 loss | batch loss 평균 |

- `# model.train()` 은 주석 처리했다. 새로 만든 모델은 기본이 훈련 모드이고, `model.eval()` 을 부르는 evaluate 는 훈련이 끝난 뒤 한 번만 쓰여서 결과는 같다

### 4. batch 단위 evaluate 함수 · torch.cat

```python
def evaluate(model, criterion, loader):
    model.eval()
    total_loss = 0
    y_predict = []                       # batch 별 예측값
    y_test2 = []                         # batch 별 정답

    with torch.no_grad():
        for x_batch, y_batch in loader:
            y_pred = model(x_batch)
            loss2 = criterion(y_pred, y_batch)
            total_loss += loss2.item()
            y_predict.append(y_pred)
            y_test2.append(y_batch)

    y_predict = torch.cat(y_predict, dim=0)   # 리스트의 batch Tensor 들을 데이터 개수 방향으로 이어 붙인다 -> (57, 1)
    y_test2 = torch.cat(y_test2, dim=0)

    return total_loss / len(loader), y_predict, y_test2

last_loss, y_predict, y_test2 = evaluate(model, criterion, test_loader)

y_predict = y_predict.detach().cpu().numpy()
y_predict = np.round(y_predict)          # numpy 로 바꾼 다음이라 torch.round 대신 np.round
y_test2 = y_test2.cpu().numpy()
acc = accuracy_score(y_test2, y_predict)
# 최종 Loss:  2.013155460357666
# acc : 0.9649122807017544
```

- evaluate 가 (평균 loss, 전체 예측값, 전체 정답) 3 개를 반환 → 정답도 test_loader 에서 꺼낸 순서 그대로 모은다
- test 57 개는 batch_size=100 보다 작아서 batch 1 개, california 는 test 2064 개라 batch 21 개를 이어 붙인다
- `no_grad` 안에서 예측해서 `.detach()` 는 없어도 되지만 붙여도 같다
- 마지막 train loss 약 0.0000007, test loss 2.013 → 과적합. acc 는 torch14 (0.965) 와 같지만 갱신 횟수가 6 배라 train loss 는 더 작고 test loss 는 더 크다

### 5. 같이 공부하는 친구 코드의 class Model 차이

```python
self.silu = nn.SiLU()       # SiLU(x) = x * sigmoid(x), ReLU 와 비슷하지만 0 근처가 부드럽다
print("확인~~")             # Model(30, 1) 로 객체를 만들 때 한 번 출력된다

x = self.linear3(x)
x = self.silu(x)            # torch14 는 relu
```

- 그 밖에 `train_size=0.9` 대신 `test_size=0.1` (같은 분할)

### 6. batch 훈련을 다중 분류 · 회귀에 쓰기 (torch15_DataLoader00_iris · 01_california · 08_wine)

cancer 코드에서 아래 부분만 바꿨다 (batch_size=100, SiLU 구조, test_size=0.1, random_state=337, lr=0.01, 200 epoch, SEED = 333 은 그대로). wine 은 iris 에서 데이터 · 입력 크기만 바꿨다.

| | cancer (이진 분류) | iris · wine (다중 분류) | california (회귀) |
|---|---|---|---|
| 데이터 | `load_breast_cancer` | `load_iris` (150, 4) · `load_wine` (178, 13) | `fetch_california_housing` (20640, 8) |
| stratify | `stratify=y` | `stratify=y` | 없음 |
| y | `float32` + `unsqueeze(1)` | `torch.long` (N,) | `float32` + `unsqueeze(1)` |
| 모델 | `Model(30, 1)` + Sigmoid | `Model(4, 3)` · `Model(13, 3)`, Sigmoid 없음 | `Model(8, 1)`, Sigmoid 없음 |
| 손실 함수 | `nn.BCELoss()` | `nn.CrossEntropyLoss()` | `nn.MSELoss()` |
| 예측값 변환 | `np.round` | `np.argmax(axis=1)` | 없음 |
| train / test | 512 / 57 | 135 / 15 · 160 / 18 | 18576 / 2064 |
| train batch | 6 | 2 (100, 35) · 2 (100, 60) | 186 (100 × 185 + 76) |
| 결과 | acc 0.965 | acc 1.0 · acc 1.0 | r2 0.793 |

```python
y_predict = np.argmax(y_predict, axis=1)   # iris · wine : 3 개 logit 중 가장 큰 값의 위치 = 클래스 번호
r2 = r2_score(y_test2, y_predict)          # california : 반올림 · argmax 없이 그대로
```

- iris 결과 : 최종 Loss 1.63e-05, 첫 test 데이터 logit `[113.96, -65.45, -51.13]` → 0
- wine 결과 : 최종 Loss 0.0063, 첫 test 데이터 logit `[-5.21, -7.20, 12.33]` → 2
- california : epoch 1 번에 186 번 갱신 → 200 epoch 동안 37200 번 갱신, torch14_class01_california (r2 0.684) 보다 좋아졌지만 훈련 시간은 더 걸린다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch15_DataLoader06_cancer.py` | torch14_class06_cancer 베이스 (같이 공부하는 친구 코드, 주석 정리), TensorDataset · DataLoader · 이터레이터 · batch train / evaluate · torch.cat · np.round |
| `Pytorch/torch15_DataLoader00_iris.py` | torch15_DataLoader06_cancer 베이스, batch 훈련 다중 분류 (torch.long · CrossEntropyLoss · np.argmax) |
| `Pytorch/torch15_DataLoader01_california.py` | torch15_DataLoader06_cancer 베이스, batch 훈련 회귀 (stratify 없음 · MSELoss · r2_score) |
| `Pytorch/torch15_DataLoader08_wine.py` | torch15_DataLoader00_iris 베이스, batch 훈련 다중 분류 load_wine (`Model(13, 3)`) |
| `docs/Day72.md` | Day72 학습 기록 신규 작성 |
| `docs/Day69.md` | 하단 nav에 Day72 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day72 · docs/) / 진행도(72일, 90%) 갱신 (수정) |

---

## 💻 핵심 개념

```
TensorDataset(x, y)                       x · y 를 하나의 데이터셋으로 묶기, dataset[i] -> (x, y)
DataLoader(dataset, batch_size, shuffle)  batch 단위로 꺼내 주는 iterable, len() = batch 개수
for x_batch, y_batch in loader:           batch 하나씩 꺼내기
next(iter(loader))                        이터레이터로 batch 하나 꺼내기 (loader[0] 은 TypeError)
total_loss / len(loader)                  epoch loss = batch loss 평균
torch.cat(list, dim=0)                    batch 별 Tensor 를 데이터 개수 방향으로 이어 붙이기
```

### 전체 흐름

```
x, y (Tensor) ─ TensorDataset ─> train_set ─ DataLoader(batch_size=100) ─> train_loader
                                                                             │
epoch 반복 ─> train(loader) : batch 마다 zero_grad -> model -> loss -> backward -> step
            └> evaluate(loader) : batch 마다 예측 -> 리스트 append -> torch.cat -> 지표 계산
```

---

## 성과

- TensorDataset 으로 x · y 를 묶고 인덱스로 (x, y) 를 꺼내 확인했다
- DataLoader 의 batch 개수와 인덱스 접근 TypeError, for 문 · iter() · next() 로 꺼내는 방법을 확인했다
- train · evaluate 함수를 loader 를 받아 batch 단위로 반복하도록 바꾸고 torch.cat 으로 예측값을 합쳤다
- 친구 코드 (cancer) 를 내 스타일로 주석 정리하고 결과 acc 0.965 를 그대로 재현했다
- 같은 batch 훈련 코드를 iris · wine (acc 1.0) · california (r2 0.793) 에 썼다

---

## 💡 주요 학습 포인트

1. **TensorDataset**: x · y 짝을 묶어 `dataset[i]` 로 (x, y) 를 꺼낸다
2. **DataLoader**: `batch_size` 로 나누고 `shuffle=True` 로 epoch 마다 섞는다, test 는 `shuffle=False`
3. **iterable**: DataLoader 는 인덱스로 못 꺼내고 for 문 · `iter()` · `next()` 로 꺼낸다
4. **batch 훈련**: epoch 1 번에 가중치를 `len(loader)` 번 갱신, batch 마다 `zero_grad`
5. **epoch loss**: batch loss 를 더해서 `len(loader)` 로 나눈 평균
6. **torch.cat(dim=0)**: batch 별 예측 · 정답을 하나로 이어 붙여 지표 계산
7. **문제 유형별 변경**: y 자료형 · Sigmoid · 손실 함수 · np.round / np.argmax / 그대로

---

[⬅️ Day69](Day69.md) · [🏠 전체 목차](../README.md) · [Day73 ➡️](Day73.md)
