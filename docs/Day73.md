# Day73 - PyTorch torchvision MNIST DNN (.data / 255. · reshape · view · TensorDataset · DataLoader) & acc 를 함께 반환하는 train / evaluate

**학습 기간:** 2026-12-15

> torchvision 의 **`MNIST(path, train, download=True)`** 로 손글씨 숫자 이미지를 받아서, `dataset[i]` 가 (PIL image, 정답) tuple 인 것과 `.data` · `.targets` 로 전체를 꺼내는 방법을 확인했다.
>
> `.data / 255.` 로 0 ~ 1 scaling 하고 `reshape(-1, 784)` · `view(-1, 784)` 로 한 줄로 펴서 Day72 의 `TensorDataset` · `DataLoader(batch_size=32)` 로 나눴다. 모델은 층마다 `nn.Sequential(Linear, ReLU)` 블록으로 묶은 **class DNN** 으로 만들었다.
>
> train · evaluate 함수는 batch 마다 데이터를 `.to(DEVICE)` 로 GPU 에 올리고 `(argmax == 정답).float().mean()` 으로 **acc 를 함께 계산해 (평균 loss, 평균 acc) 를 반환**하도록 바꿔서, epoch 마다 loss · acc · val_loss · val_acc 를 출력했다 (val_acc 0.958).

---

## 🎯 한눈에 보기

| 코드 | 결과 | 의미 |
|---|---|---|
| `type(train_dataset)` | `<class 'torchvision.datasets.mnist.MNIST'>` | torchvision Dataset |
| `train_dataset[59999]` | `(<PIL.Image.Image image mode=L size=28x28 ...>, 8)` | (image, 정답) tuple, mode=L 은 흑백 |
| `np.array(image).shape` | `(28, 28)` | pixel 값 0 ~ 255 (uint8) |
| `train_dataset.data/255.` · `.targets` | `torch.Size([60000, 28, 28])` · `torch.Size([60000])` | 전체 image · 정답, 0.0 ~ 1.0 |
| `x_train.reshape(-1,784)` · `x_test.view(-1, 784)` | `[60000, 784]` · `[10000, 784]` | 한 줄로 펴기 |
| `DataLoader(..., batch_size = 32)` | train 1875 개 · test 313 개 batch | |
| EPOCH 10 결과 | loss 0.1137 · acc 0.967 · val_loss 0.1375 · val_acc 0.958 | SEED = 333 이라 다시 실행해도 같다 |

---

## 📖 핵심 학습 내용

### 1. torchvision MNIST 불러오기 · 전처리 (torch16_1_mnist)

```python
from torchvision.datasets import MNIST

path = './_data/torch/'
train_dataset = MNIST(path, train = True, download = True)
test_dataset = MNIST(path, train = False, download = True)

print(type(train_dataset))   # <class 'torchvision.datasets.mnist.MNIST'>
print(train_dataset[59999])  # (<PIL.Image.Image image mode=L size=28x28 at 0x...>, 8) -> (image, 정답) tuple

image, label = train_dataset[59999]
print(label)                         # 8
print(np.array(image).shape)         # (28, 28), pixel 값 0 ~ 255 (uint8)

x_train, y_train = train_dataset.data/255., train_dataset.targets
x_test, y_test = test_dataset.data/255., test_dataset.targets
print(x_train.shape, y_train.shape)  # torch.Size([60000, 28, 28]) torch.Size([60000])
print(np.min(x_train.numpy()), np.max(x_train.numpy()))   # 0.0 1.0

x_train = x_train.reshape(-1,784)    # torch.Size([60000, 784])
x_test = x_test.view(-1, 784)        # torch.Size([10000, 784])

train_dset = TensorDataset(x_train, y_train)
test_dset = TensorDataset(x_test, y_test)
train_loader = DataLoader(train_dset, batch_size = 32, shuffle = True,)   # batch 1875 개
test_loader = DataLoader(test_dset, batch_size = 32, shuffle = False,)    # batch 313 개
```

- `download = True` : `./_data/torch/MNIST/` 에 없으면 내려받는다
- `dataset[i]` 는 (PIL image, 정답) tuple, 전체 data 는 `.data` (uint8 Tensor) · `.targets`
- `reshape` · `view` 둘 다 모양만 바꾼다 (`view` 는 memory 가 연속일 때만 가능)
- 원래 주석의 `train_dataset[59999]` 정답 5 · `x_test.shape` 의 60000 은 실행 결과와 달라 8 · 10000 으로 고쳤다

### 2. class DNN (nn.Sequential 블록) · acc 를 함께 반환하는 train / evaluate

```python
class DNN(nn.Module):
    def __init__(self, num_features):
        # super().__init__()
        super(DNN, self).__init__()
        self.hidden_layer1 = nn.Sequential(
            nn.Linear(num_features, 128),
            nn.ReLU()
        )
        ...                                    # 128 -> 128 -> 64 -> 64 -> 32
        self.output_layer = nn.Linear(32, 10)

    def forward(self, x):
        x = self.hidden_layer1(x)
        ...
        x = self.output_layer(x)
        return x

model = DNN(784).to(DEVICE)
criterion = nn.CrossEntropyLoss()
optimizer = optim.Adam(model.parameters(), lr = 1e-4)  # 1e-4 = 0.0001

def train(model, criterion, optimizer, loader):
    model.train()
    epoch_loss = 0
    epoch_acc = 0
    for x_batch, y_batch in loader:
        x_batch, y_batch = x_batch.to(DEVICE), y_batch.to(DEVICE)
        optimizer.zero_grad()
        hypothesis = model(x_batch)
        loss = criterion(hypothesis, y_batch)
        loss.backward()
        optimizer.step()
        y_predict = torch.argmax(hypothesis, 1)
        acc = (y_predict == y_batch).float().mean()
        epoch_loss += loss.item()
        epoch_acc += acc
    return epoch_loss / len(loader), epoch_acc / len(loader)

EPOCH = 10
for epoch in range(1, EPOCH+1):
    loss, acc = train(model, criterion, optimizer, train_loader)
    val_loss, val_acc = evaluate(model, criterion, test_loader)
    print(f'epoch: {epoch}, loss: {loss:.4f}, acc:{ acc:.3f}, val_loss: {val_loss:.4f}, val_acc: {val_acc:.3f}')
# epoch: 10, loss: 0.1137, acc:0.967, val_loss: 0.1375, val_acc: 0.958
# 최종 Loss : 0.1374906473525297
# 최종 Acc : tensor(0.9584, device='cuda:0')
```

| torch15 (DataLoader) | torch16 |
|---|---|
| 데이터 전체를 미리 `.to(DEVICE)` | batch 마다 `x_batch.to(DEVICE)` |
| train 은 loss 만 반환 | `(평균 loss, 평균 acc)` 반환, acc 는 `(argmax == 정답).float().mean()` |
| 훈련이 끝난 뒤 한 번 평가 | epoch 마다 train -> evaluate (keras 의 validation_data 와 비슷) |
| `# model.train()` 주석 | evaluate 가 `model.eval()` 로 바꾸므로 train 에서 매번 `model.train()` |

- `super(DNN, self).__init__()` 는 `super().__init__()` 와 같은 코드
- `epoch_acc += acc` 를 `.item()` 없이 GPU Tensor 로 더해서 최종 Acc 가 `tensor(0.9584, device='cuda:0')` 로 나온다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `Pytorch/torch16_1_mnist.py` | torchvision MNIST, `.data/255.` · reshape · view, TensorDataset · DataLoader(32), class DNN (nn.Sequential 블록), acc 를 함께 반환하는 train / evaluate, epoch 마다 val_loss · val_acc 출력 |
| `docs/Day73.md` | Day73 학습 기록 신규 작성 |
| `docs/Day72.md` | 하단 nav에 Day73 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(Pytorch/ Day73 · _data/torch/ · docs/) / 진행도(73일, 91%) 갱신 (수정) |

---

## 💻 핵심 개념

```
MNIST(path, train=True, download=True)        torchvision 데이터 받기, dataset[i] -> (image, 정답)
dataset.data / dataset.targets                전체 image (uint8 Tensor) / 정답
x.reshape(-1, 784) / x.view(-1, 784)          (N, 28, 28) -> (N, 784)
nn.Sequential(nn.Linear(...), nn.ReLU())      층 하나를 블록으로 묶어 class 안에서 사용
x_batch.to(DEVICE)                            batch 마다 GPU 로
(y_predict == y_batch).float().mean()         batch 정확도
return epoch_loss / len(loader), epoch_acc / len(loader)   batch 평균 loss · acc
```

---

## 성과

- torchvision 으로 MNIST 를 내려받아 (image, 정답) 구조와 .data · .targets 를 확인했다
- 이미지를 0 ~ 1 로 scaling 하고 784 개로 펴서 TensorDataset · DataLoader 로 batch 훈련을 했다
- nn.Sequential 블록으로 class DNN 을 만들고 train / evaluate 에서 acc 를 함께 계산했다
- epoch 마다 val_loss · val_acc 를 출력해 10 epoch 에 val_acc 0.958 을 얻었다

---

## 💡 주요 학습 포인트

1. **torchvision.datasets.MNIST**: `MNIST(path, train, download)`, `dataset[i]` 는 (image, 정답) tuple
2. **.data / 255.**: uint8 0 ~ 255 를 0 ~ 1 실수로
3. **reshape · view**: 모양만 바꾼다, view 는 memory 가 연속일 때만
4. **nn.Sequential 블록**: Linear + ReLU 를 묶어 hidden_layer 로 사용
5. **batch 마다 .to(DEVICE)**: 큰 image 데이터는 batch 단위로 GPU 에 올린다
6. **acc 계산**: `(argmax == 정답).float().mean()` 을 batch 평균, `.item()` 없이 더하면 GPU Tensor
7. **model.train() · model.eval()**: epoch 마다 evaluate 가 eval 로 바꾸므로 train 에서 다시 켠다

---

[⬅️ Day72](Day72.md) · [🏠 전체 목차](../README.md) · [Day74 ➡️](Day74.md)
