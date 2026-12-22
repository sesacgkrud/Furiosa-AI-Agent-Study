# Day76 - PyTorch RNN · LSTM 시계열 예측 (nn.RNN · nn.LSTM · batch_first · x[:, -1, :]) & reshape · view · contiguous

**학습 기간:** 2026-12-18

> keras SimpleRNN 으로 했던 시계열 예제 (1 ~ 10 에서 3 개씩 보고 다음 값 맞추기) 를 PyTorch 로 옮겼다. x 를 **(N, timesteps, features) = (7, 3, 1)** 로 바꾸고 `TensorDataset` · `DataLoader(batch_size=2)` 로 나눈 다음, **`nn.RNN(input_size=1, hidden_size=32, batch_first=True)`** 의 출력 (2, 3, 32) 를 펴서 Linear 에 넣고 torchinfo summary 로 확인했다 (torch19_RNN1).
>
> 출력 중 **마지막 timestep `x[:, -1, :]`** 만 쓰도록 바꾸면서 fc1 입력 크기를 32 로 맞췄고 (안 맞추면 `mat1 and mat2 shapes cannot be multiplied` 에러), MSELoss 로 500 epoch 훈련 · r2_score 평가 · [7, 8, 9] 다음 값 예측까지 했다 (torch19_RNN2).
>
> RNN 출력을 펼 때 **`reshape` 는 되지만 `view` 는 RuntimeError** 가 나는 것을 확인하고 **`.contiguous()`** 로 해결했다 (torch20). 마지막으로 같은 코드를 **`nn.LSTM`** 으로 바꿔 parameter 4 배 · 더 정확한 예측을 확인했다 (torch21).

---

## 🎯 한눈에 보기

| 파일 | 모델 | RNN 출력 처리 | parameter | 결과 ([7, 8, 9] -> 정답 10) |
|---|---|---|---|---|
| torch19_RNN1 | nn.RNN(1, 32) + Linear 96 -> 16 -> 8 -> 1 | `reshape(-1, 3*32)` | 2,817 | summary 만 (훈련 없음) |
| torch19_RNN2 | nn.RNN(1, 32) + Linear 32 -> 16 -> 8 -> 1 | `x[:, -1, :]` 마지막 timestep | 1,793 | loss 0.00086 · r2 0.99977 · 예측 9.940 |
| torch20_view_contiguous | nn.RNN(1, 32) + Linear 96 -> 16 -> 8 -> 1 | `contiguous()` -> `view(-1, 3*32)` | 2,817 | loss 0.00041 · r2 0.99990 · 예측 9.973 |
| torch21_LSTM1 | nn.LSTM(1, 32) + Linear 32 -> 16 -> 8 -> 1 | `x[:, -1, :]` | 5,153 | loss 0.00015 · r2 0.99996 · 예측 9.993 |

- 모두 SEED = 333, 다시 실행해도 같은 값 (평가는 data 가 7 개라 train_loader 로 했다)

---

## 📖 핵심 학습 내용

### 1. 시계열 data 를 RNN 입력 모양으로 (torch19_RNN1)

```python
datasets = np.array([1,2,3,4,5,6,7,8,9,10])     # 원본 시계열 (x, y 로 자르기 전)

# 한 칸씩 밀면서 3개 묶음을 만든다 -> 마지막 묶음이 [7,8,9] 라 7줄이 나온다
x = np.array([[1,2,3], [2,3,4], [3,4,5], [4,5,6], [5,6,7], [6,7,8], [7,8,9]])
y = np.array([4,5,6,7,8,9,10])                  # 각 묶음의 '다음 값' 이 정답이다
print(x.shape, y.shape)                         # (7, 3) (7,)

x = x.reshape(x.shape[0], x.shape[1], 1)        # 2차원에서 3차원으로 변환
print(x.shape)                                  # (7, 3, 1) -> (N, timesteps, features)

x = torch.tensor(x, dtype=torch.float32).to(DEVICE)
y = torch.tensor(y, dtype=torch.float32).unsqueeze(1).to(DEVICE)  # (7,) -> (7, 1)

train_set = TensorDataset(x, y)
train_loader = DataLoader(train_set, batch_size=2, shuffle=True)  # 7 개 -> batch 4 개 (2, 2, 2, 1)

aaa = iter(train_loader)
bbb = next(aaa)
print(bbb)
# [tensor([[[5.], [6.], [7.]],
#          [[6.], [7.], [8.]]], device='cuda:0'), tensor([[8.], [9.]], device='cuda:0')]
```

- 첫 batch 는 x (2, 3, 1) · y (2, 1), shuffle=True 라 [5,6,7] · [6,7,8] 이 나왔다 (Day72 iter · next)

### 2. nn.RNN 모델 · summary (torch19_RNN1)

```python
class RNN(nn.Module):
    def __init__(self):
        super().__init__()
        # model.add(SimpleRNN(32, input_shape=(3,1)))
        self.rnn_layer1 = nn.RNN(
            input_size=1,          # features 1 개 (keras input_dim)
            hidden_size=32,        # 출력 node 수 = keras SimpleRNN 의 units
            batch_first=True,      # 입력 · 출력을 (batch, timesteps, features) 순서로
        )
        self.fc1 = nn.Linear(3*32, 16)
        self.fc2 = nn.Linear(16, 8)
        self.fc3 = nn.Linear(8, 1)
        self.relu = nn.ReLU()

    def forward(self, x):
        x, _  = self.rnn_layer1(x)  # 출력 (2, 3, 32), _ 는 마지막 hidden state
        x = x.reshape(-1, 3*32)     # (2, 96)
        x = self.fc1(x)
        x = self.fc2(x)
        x = self.relu(x)
        x = self.fc3(x)
        return(x)

summary(model, (2, 3, 1))
# ├─RNN: 1-1                               [2, 3, 32]                1,120
# ├─Linear: 1-2                            [2, 16]                   1,552
# ├─Linear: 1-3                            [2, 8]                    136
# ├─ReLU: 1-4                              [2, 8]                    --
# ├─Linear: 1-5                            [2, 1]                    9
# Total params: 2,817
```

| 부분 | 의미 |
|---|---|
| `nn.RNN(input_size, hidden_size, batch_first)` | keras `SimpleRNN(units, input_shape=(timesteps, input_dim))` |
| `x, _ = self.rnn_layer1(x)` | (출력, 마지막 hidden state) 2 개를 돌려준다, hidden state 는 쓰지 않아서 `_` |
| `batch_first=True` | (batch, timesteps, input_dim), default False 는 (timesteps, batch, input_dim) → 항상 넣어주기 |
| RNN parameter 1,120 | 1 * 32 + 32 * 32 + 32 + 32 (입력 weight + hidden weight + bias 2 개) |
| fc1 parameter 1,552 | 96 * 16 + 16 |

### 3. 마지막 timestep 만 쓰기 · 훈련 · 예측 (torch19_RNN2)

```python
        # 에러 : mat1 and mat2 shapes cannot be multiplied (2x32 and 96x16)
        # 원인 : forward 를 reshape(-1, 3*32) -> x[:, -1, :] 로 바꿔서 fc1 입력이 96 -> 32 로 줄었는데
        #        fc1 의 입력 크기는 3*32(=96) 그대로였다
        # 수정 : nn.Linear(3*32, 16) -> nn.Linear(32, 16)
        self.fc1 = nn.Linear(32, 16)

    def forward(self, x):
        x, _  = self.rnn_layer1(x)
        # x = x.reshape(-1, 3*32)     # (2, 3*32)
        x = x[:, -1, :]               # (2, 3, 32) -> (2, 32) 마지막 timestep 만 사용

criterion = nn.MSELoss()                        # 회귀
optimizer = optim.Adam(model.parameters(), lr=0.001)

epochs = 500
for epoch in range(1, epochs + 1):
    loss = train(model, criterion, optimizer, train_loader)
    if epoch % 50 == 0:
        print("epoch: {}, loss: {}".format(epoch, loss))

last_loss, y_predict, y_true = evaluate(model, criterion, train_loader)
r2 = r2_score(y_true.cpu().numpy(), y_predict.cpu().numpy())

x_predict = np.array([7,8,9]).reshape(1, 3, 1)  # (3,) -> (N, timesteps, features)
x_predict = torch.tensor(x_predict, dtype=torch.float32).to(DEVICE)
with torch.no_grad():
    result = model(x_predict)                   # (1, 1)
print('[7, 8, 9] 의 예측값 :', result.item())
# 최종 Loss:  0.0008628646901343018
# r2 : 0.999765932559967
# [7, 8, 9] 의 예측값 : 9.940287590026855
```

- `x[:, -1, :]` : 3 timestep 중 마지막 출력만 쓴다 (keras SimpleRNN 의 기본 `return_sequences=False` 와 같은 모양) → Linear 가 작아져 parameter 2,817 -> 1,793
- evaluate 는 batch 별 예측 · 정답을 리스트에 모아 `torch.cat` (shuffle=True 라 정답도 같은 순서로 모아야 한다)
- data 가 7 개뿐이라 r2 는 train_loader 로 평가한 값

### 4. reshape · view · contiguous (torch20_view_contiguous)

```python
        self.fc1 = nn.Linear(3*32, 16)          # 3 timestep 을 모두 펴서 입력 96

    def forward(self, x):
        x, _  = self.rnn_layer1(x)

        # (1) reshape : 잘 돌아간다
        # x = x.reshape(-1, 3*32)     # (2, 3*32)

        # (2) view : Error (view 는 memory 가 연속인 Tensor 에만 쓸 수 있다)
        # x = x.view(-1, 3*32)
        # RuntimeError:
        # view size is not compatible with input tensor's size and stride (at least one dimension spans across two contiguous subspaces).
        # Use .reshape(...) instead.

        # (3) view 를 꼭 쓰고 싶으면 .contiguous() 로 memory 를 연속으로 만든 다음 view
        x = x.contiguous()
        x = x.view(-1, 3*32)                    # (2, 3, 32) -> (2, 96)
# 최종 Loss:  0.00041026707913260907
# r2 : 0.9999015927314758
# [7, 8, 9] 의 예측값 : 9.972517967224121
```

| 방법 | 결과 | 이유 |
|---|---|---|
| `x.reshape(-1, 3*32)` | 된다 | memory 가 연속이 아니면 복사해서 바꾼다 |
| `x.view(-1, 3*32)` | RuntimeError | view 는 memory 를 그대로 다시 읽기만 한다 |
| `x.contiguous().view(-1, 3*32)` | 된다 | contiguous 가 연속인 memory 로 복사한 Tensor 를 돌려준다 (이미 연속이면 그대로) |

- `batch_first=True` 인 nn.RNN 출력은 memory 상 (timesteps, batch, hidden) 순서를 (batch, timesteps, hidden) 으로 뒤집어 보여주는 것이라 연속이 아니다 (stride `(32, 64, 1)`, `is_contiguous()` False)
- 원래 주석의 summary 는 torch19_RNN2 결과 (528 · 1,793) 를 그대로 적어 둔 것이라 실행 결과 (fc1 1,552 · Total 2,817) 로 고쳤다

### 5. nn.LSTM (torch21_LSTM1)

```python
class LSTM(nn.Module):
    def __init__(self):
        super().__init__()
        self.lstm_layer1 = nn.LSTM(
            input_size=1,
            hidden_size=32,
            batch_first=True,
        )
        self.fc1 = nn.Linear(32, 16)
        ...

    def forward(self, x):
        x, _  = self.lstm_layer1(x)   # "_" = (h_n, c_n) : hidden state 와 cell state 2 개
        x = x[:, -1, :]
        ...

model = LSTM().to(DEVICE)
# ├─LSTM: 1-1                              [2, 3, 32]                4,480
# Total params: 5,153
# 최종 Loss:  0.00014528062365570804
# r2 : 0.9999600648880005
# [7, 8, 9] 의 예측값 : 9.99279499053955
```

- nn.LSTM 은 nn.RNN 과 인자가 같다 (keras LSTM)
- gate 4 개 (input · forget · cell · output) 라 parameter 가 RNN 의 4 배 (1,120 -> 4,480)
- torch19_RNN2 (예측 9.940) 보다 loss 가 작고 10 에 더 가깝다
- 처음 메모는 "torch19_RNN1.py 베이스" 였지만 x[:, -1, :] · 훈련 · 예측 코드까지 들어 있어서 torch19_RNN2 베이스로 정리했다, summary 주석도 RNN 결과를 그대로 적어 둔 것이라 실행 결과 (LSTM · 4,480 · 5,153) 로 고쳤다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch19_RNN1.py` | torch18_summary 베이스 (+ keras54_RNN1 data), (7, 3, 1) 시계열 · DataLoader(2) · iter · next, nn.RNN(1, 32, batch_first) · reshape(-1, 3*32), torchinfo summary |
| `Pytorch/torch19_RNN2.py` | torch19_RNN1 베이스, x[:, -1, :] · fc1 32 (shape 에러 해결), MSELoss 500 epoch 훈련 · evaluate (torch.cat) · r2_score · [7, 8, 9] 예측 |
| `Pytorch/torch20_view_contiguous.py` | torch19_RNN2 베이스, reshape · view (RuntimeError) · contiguous().view 비교 |
| `Pytorch/torch21_LSTM1.py` | torch19_RNN2 베이스, nn.LSTM, (h_n, c_n), parameter 4,480 |
| `docs/Day76.md` | Day76 학습 기록 신규 작성 |
| `docs/Day74.md` | 하단 nav에 Day76 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day76 · docs/) / 진행도(76일, 95%) 갱신 (수정) |

---

## 💻 핵심 개념

```
x.reshape(N, timesteps, features)                 RNN 입력 3 차원 (7, 3, 1)
nn.RNN(input_size, hidden_size, batch_first=True) keras SimpleRNN, 출력 (batch, timesteps, hidden)
nn.LSTM(input_size, hidden_size, batch_first=True) keras LSTM, 사용법은 nn.RNN 과 같다
x, _ = rnn(x)                                     RNN : _ = h_n / LSTM : _ = (h_n, c_n)
x[:, -1, :]                                       마지막 timestep 만 (batch, hidden)
x.reshape(-1, 3*32)                               모든 timestep 펴기 (batch, timesteps * hidden)
x.contiguous().view(-1, 3*32)                     view 전에 memory 를 연속으로
```

### RNN 출력 처리 두 가지

```
(2, 3, 1) ─ nn.RNN ─> (2, 3, 32) ─┬─ reshape / contiguous().view ─> (2, 96) ─> Linear(96, 16)   torch19_RNN1 · torch20
                                  └─ x[:, -1, :] ───────────────> (2, 32) ─> Linear(32, 16)   torch19_RNN2 · torch21
```

---

## 성과

- keras SimpleRNN 시계열 예제를 PyTorch nn.RNN 으로 옮기고 summary 로 parameter 를 직접 계산해 확인했다
- 마지막 timestep 만 쓰도록 바꾸면서 생긴 shape 에러를 fc1 입력 크기로 해결했다
- 훈련 · 평가 · 예측까지 해서 [7, 8, 9] 다음 값을 9.94 로 예측했다
- RNN 출력에 view 가 안 되는 이유 (memory 연속) 를 확인하고 contiguous 로 해결했다
- nn.LSTM 으로 바꿔 parameter 4 배, 예측 9.993 으로 더 정확한 것을 확인했다

---

## 💡 주요 학습 포인트

1. **RNN 입력 모양**: (N, timesteps, features), 시계열은 reshape 로 features 1 차원을 붙인다
2. **nn.RNN**: `input_size` · `hidden_size` · `batch_first=True` (항상), 출력과 hidden state 2 개를 돌려준다
3. **x[:, -1, :]**: 마지막 timestep 만 쓰면 Linear 입력은 hidden_size
4. **shape 에러**: `mat1 and mat2 shapes cannot be multiplied` 는 Linear 입력 크기와 들어온 크기가 다를 때
5. **reshape · view · contiguous**: view 는 연속 memory 만, reshape · contiguous 는 필요하면 복사
6. **nn.LSTM**: 사용법은 RNN 과 같고 `_` 가 (h_n, c_n), parameter 4 배
7. **summary 주석**: 코드를 바꾸면 결과 주석도 실행해서 다시 확인한다

---

[⬅️ Day74](Day74.md) · [🏠 전체 목차](../README.md) · [Day78 ➡️](Day78.md)
