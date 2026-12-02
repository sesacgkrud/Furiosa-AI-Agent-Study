# Day63 - PyTorch 평가 · 예측 (model.train · model.eval · torch.no_grad) & GPU 에서 훈련 (torch.device · .to(DEVICE))

**학습 기간:** 2026-12-01

> Day62 에 만든 PyTorch 선형 회귀 (torch04_1) 에 **#4. 평가, 예측** 을 추가했다. keras 의 `model.evaluate` 대신 `evaluate` 함수를 직접 만들어 `model.eval()` 로 평가 모드로 바꾸고 `with torch.no_grad():` 안에서 loss 를 계산했다. 새 데이터 4 를 넣어 예측값을 확인했다.
>
> torch04_1 을 베이스로 torch04_2_gpu 를 만들어, `torch.device` 로 장치를 정하고 데이터 · 모델 · 예측할 새 데이터를 `.to(DEVICE)` 로 GPU 에 올려 훈련 · 평가 · 예측했다. 예측할 새 데이터에 `.to(DEVICE)` 를 빼면 CPU tensor 와 GPU 모델이 만나 `RuntimeError` 가 나는 것을 확인하고 고쳤다.

---

## 🎯 한눈에 보기

| 파일 | 내용 | 결과 (실행 예) |
|---|---|---|
| torch04_1 (수정) | CPU 훈련 + `evaluate` 함수 (`model.eval` · `torch.no_grad`) + 4 예측 | 최종 loss 0.0488, 4 → 3.5571 |
| torch04_2_gpu | torch04_1 을 `torch.device` · `.to(DEVICE)` 로 GPU 에서 실행 | 최종 loss 0.0255, 4 → 3.6799 (`device='cuda:0'`) |

- 시드를 고정하지 않아 실행마다 loss · 예측값이 다르다

---

## 📖 핵심 학습 내용

### 1. 평가 · 예측 (torch04_1 #4 추가)

```python
def train(model, criterion, optimizer, x, y):
    # model.train()         # default (훈련 모드)
    optimizer.zero_grad()
    ...

#4. 평가, 예측
# loss = model.evaluate(x, y)
def evaluate(model, criterion, x, y):
    model.eval() # 평가 모드 -> DropOut과 BatchNormalization 배제

    with torch.no_grad():
        y_predict = model(x)
        loss2 = criterion(y, y_predict)

    return loss2.item()

last_loss = evaluate(model, criterion, x, y)
print("최종 loss :", last_loss)                 # 최종 loss : 0.04876906797289848

result = model(torch.Tensor([[4]]))
print("4의 예측값 :", result)                   # tensor([[3.5571]], grad_fn=<AddmmBackward0>)
print("4의 예측값 :", result.item())            # 3.557054042816162
```

| 코드 | 의미 |
|---|---|
| `model.train()` | 훈련 모드, 모델을 만들면 기본값이라 생략 가능 |
| `model.eval()` | 평가 모드, Dropout 끄기 · BatchNormalization 은 훈련 때 모아 둔 평균 · 분산 사용 |
| `with torch.no_grad():` | 블록 안에서만 기울기 계산 기록을 끈다 → 메모리 절약 · 빠름, 블록이 끝나면 자동으로 다시 켜짐 |
| `model(torch.Tensor([[4]]))` | 새 데이터를 (1, 1) 모양으로 넣어 예측 |
| `result.item()` | tensor 안의 값을 파이썬 숫자로 꺼낸다 |

- `with` : 블록 동안만 설정을 적용하고 끝나면 자동으로 되돌리는 문법 (Day59 `with open(...)` 과 같은 원리)
- PyTorch loss 함수의 인자 순서는 `(예측값, 정답)` 이다. `criterion(y, y_predict)` 는 MSE 라 순서를 바꿔도 값이 같다
- 예측은 `no_grad` 밖에서 해서 결과에 `grad_fn=<AddmmBackward0>` (기울기 계산 기록) 이 붙어 나온다

### 2. GPU 에서 훈련 · 평가 · 예측 (torch04_2_gpu)

```python
USE_CUDA = torch.cuda.is_available()
DEVICE = torch.device("cuda" if USE_CUDA else "cpu")
print("torch :", torch.__version__, "사용 DEVICE :", DEVICE)   # torch : 2.15.0+cu132 사용 DEVICE : cuda

x = torch.FloatTensor(x).unsqueeze(1).to(DEVICE)    # 데이터를 GPU 로
y = torch.FloatTensor(y).unsqueeze(1).to(DEVICE)

model = nn.Linear(1, 1).to(DEVICE)                  # 모델 가중치(w, b) 도 GPU 로

result = model(torch.Tensor([[4]]).to(DEVICE))      # 예측할 새 데이터도 GPU 로
# 최종 loss : 0.025475092232227325
# 4의 예측값 : tensor([[3.6799]], device='cuda:0', grad_fn=<AddmmBackward0>)
# 4의 예측값 : 3.6798503398895264
```

- `torch.device("cuda" / "cpu")` : 쓸 장치를 객체로 만든다 (Day62 torch03 의 문자열 device 와 같은 역할)
- `.to(DEVICE)` : tensor · 모델을 DEVICE 로 옮긴다, DEVICE 가 cuda 면 Day62 torch02 의 `.cuda()` 와 같다
- GPU 에 있는 tensor 는 출력에 `device='cuda:0'` 이 붙는다
- 훈련 · 평가 코드 (`train` · `evaluate`) 는 torch04_1 과 똑같다 → 장치만 맞추면 같은 코드가 GPU 에서 돈다

#### 실습 중 만난 에러

```python
result = model(torch.Tensor([[4]]))                 # .to(DEVICE) 를 빼먹음
# RuntimeError: Expected all tensors to be on the same device,
# but got mat1 is on cpu, different from other tensors on cuda:0
```

- 새로 만든 `torch.Tensor([[4]])` 는 기본으로 CPU 에, 모델 가중치는 GPU 에 있어서 함께 연산할 수 없다
- 에러 메시지의 `mat1` 은 첫 번째 행렬 = 입력 `[[4]]`
- 훈련 · 평가에서는 x · y 를 이미 `.to(DEVICE)` 로 올려 두어 에러가 나지 않았다
- 해결 : `torch.Tensor([[4]]).to(DEVICE)` 로 예측할 데이터도 같은 장치에 올린다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch04_1.py` | #4 평가, 예측 추가 (model.train · eval, evaluate 함수, torch.no_grad, 4 예측) (수정) |
| `Pytorch/torch04_2_gpu.py` | torch04_1 베이스, torch.device · .to(DEVICE) 로 데이터 · 모델 · 예측 데이터를 GPU 에서 훈련 · 평가 · 예측 |
| `docs/Day63.md` | Day63 학습 기록 신규 작성 |
| `docs/Day62.md` | 하단 nav에 Day63 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day63) / 진행도(63일, 79%) 갱신 (수정) |

---

## 💻 핵심 개념

### keras ↔ PyTorch 평가 · 예측

```
keras                          PyTorch
model.evaluate(x, y)           evaluate 함수 : model.eval() + with torch.no_grad(): + criterion(...).item()
model.predict(x_new)           model(x_new)  (x_new 는 모델과 같은 장치, 2 차원 모양)
```

### 장치 맞추기

```
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
x = x.to(DEVICE) / model = model.to(DEVICE) / x_new = x_new.to(DEVICE)
-> 데이터 · 모델 · 새 데이터 중 하나라도 다른 장치면 RuntimeError (same device)
```

---

## 성과

- 직접 만든 evaluate 함수로 훈련이 끝난 모델의 loss 를 구하고, 새 데이터 4 의 예측값을 확인했다
- model.eval · torch.no_grad 로 평가할 때 훈련과 다르게 동작시키는 방법을 익혔다
- torch.device · .to(DEVICE) 로 같은 훈련 코드를 GPU 에서 실행했다
- 예측 데이터를 GPU 로 옮기지 않아 난 장치 불일치 에러의 원인을 찾아 해결했다

---

## 💡 주요 학습 포인트

1. **model.train() / model.eval()**: 훈련 모드 / 평가 모드 (Dropout · BatchNormalization 동작이 바뀐다)
2. **with torch.no_grad()**: 블록 안에서 기울기 계산 기록 끄기, 평가 · 예측에 사용
3. **evaluate 함수**: keras `model.evaluate` 를 직접 구현
4. **예측**: `model(torch.Tensor([[4]]))` → `.item()` 으로 숫자 꺼내기
5. **torch.device**: `"cuda" if torch.cuda.is_available() else "cpu"`
6. **.to(DEVICE)**: 데이터 · 모델 · 새 데이터를 모두 같은 장치로
7. **same device 에러**: CPU tensor 와 GPU 모델은 함께 연산할 수 없다

---

[⬅️ Day62](Day62.md) · [🏠 전체 목차](../README.md) · [Day64 ➡️](Day64.md)
