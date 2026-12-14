# Day69 - 파이썬 클래스 상속 (__init__ 생성자 · super().__init__) & 클래스 변수 (super().babo · self.babo) & PyTorch class Model (nn.Module · forward · Dropout: iris · california · cancer · wine)

**학습 기간:** 2026-12-09

> `class Son(Father)` 로 **상속**을 만들고, 객체를 만들 때 자동으로 실행되는 **생성자 `__init__`** 와 자식 생성자 안에서 부모 생성자를 부르는 **`super().__init__(name)`** 의 실행 순서를 출력으로 확인했다 (p05_class_init01).
>
> 부모의 클래스 변수 `babo = 4` 와 자식의 클래스 변수 `cheonje = 5` 를 Son 의 `__init__` 에서 더해 **babo + cheonje = 9** 가 나오도록 만들고, 객체 · 클래스 이름으로 클래스 변수를 꺼내 보며 자식은 부모 변수를 쓸 수 있다는 것을 확인했다 (p05_class_init02).
>
> 같은 상속 구조로 PyTorch 모델을 **`class Model(nn.Module)`** 로 직접 만들었다. `__init__` 에서 `super().__init__()` 후 층을 만들고, **`forward`** 에 순전파 순서를 적고, 중간에 **`nn.Dropout(0.2)`** 를 넣었다 (torch14_class00_iris). 이 Model 을 입력 · 출력 크기만 바꿔 회귀 (california) · 이진 분류 (cancer) · 다중 분류 (wine) 에도 썼다 (torch14_class01 · 06 · 08).

---

## 🎯 한눈에 보기

| 코드 | 결과 | 의미 |
|---|---|---|
| `Father("창훈")` | Father __init__ 실행됨. / 창훈 아빠 | 객체를 만들면 `__init__` 자동 실행 |
| `Son("재민")` | Son __init__ 실행됨. → Father __init__ 실행됨. → 재민 아빠 → babo + cheonje = 9 → Son __init__ 종료. | `super().__init__` 로 부모 생성자 실행 |
| `super().babo + self.cheonje` | 9 | 부모 클래스 변수 4 + 자식 클래스 변수 5 |
| `bbb.cheonje` · `Son.cheonje` | 5 · 5 | 클래스 변수는 객체 · 클래스 이름 둘 다로 꺼낸다 |
| `aaa.babo` · `Father.babo` | 4 · 4 | |
| `bbb.babo` · `Son.babo` | 4 · 4 | Son 에 없으면 부모 Father 에서 찾아온다 (상속) |

| 파일 | 문제 | 모델 · 손실 함수 | 결과 (SEED = 333, 다시 실행해도 같음) |
|---|---|---|---|
| torch14_class00_iris | 다중 분류 (4 컬럼, 3 클래스) | `Model(4, 3)` · CrossEntropyLoss | acc 1.0 |
| torch14_class01_california | 회귀 (8 컬럼) | `Model(8, 1)` · MSELoss | r2 0.684 |
| torch14_class06_cancer | 이진 분류 (30 컬럼) | `Model(30, 1)` + Sigmoid · BCELoss | acc 0.965 (57 개 중 55 개) |
| torch14_class08_wine | 다중 분류 (13 컬럼, 3 클래스) | `Model(13, 3)` · CrossEntropyLoss | acc 1.0 (18 개 모두) |

---

## 📖 핵심 학습 내용

### 1. 상속과 생성자 실행 순서 (p05_class_init01)

```python
class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨.")
        print(self.name, "아빠")

    babo = 4

aaa = Father("창훈")
# Father __init__ 실행됨.
# 창훈 아빠

class Son(Father):
    def __init__(self, name):
        print("Son __init__ 실행됨.")
        super().__init__(name)
        print("Son __init__ 종료.")

    cheonje = 5

bbb = Son("재민")
# Son __init__ 실행됨.
# Father __init__ 실행됨.
# 재민 아빠
# Son __init__ 종료.
```

- `class Son(Father)` : Son 이 Father 를 상속받는다 (부모의 메서드 · 변수를 그대로 물려받음)
- `__init__(self, name)` : 객체를 만들 때 자동으로 실행되는 생성자, `self.name = name` 은 객체마다 따로 갖는 인스턴스 변수
- `super().__init__(name)` : 자식 생성자 안에서 부모 생성자를 불러 이름 저장 · 출력을 실행한다 → Son 시작 → Father → Son 종료 순서
- `babo = 4` · `cheonje = 5` : 메서드 밖, 클래스 안에 쓴 클래스 변수

### 2. 부모 · 자식 클래스 변수 꺼내 쓰기 (p05_class_init02)

```python
class Son(Father):
    def __init__(self, name):
        print("Son __init__ 실행됨.")
        super().__init__(name)
        print("babo + cheonje =", super().babo + self.cheonje)
        # print("babo + cheonje =", self.babo + self.cheonje)
        print("Son __init__ 종료.")

    cheonje = 5

bbb = Son("재민")      # ... babo + cheonje = 9 ...

print(bbb.cheonje) # 5
print(Son.cheonje) # 5
print(aaa.babo)    # 4
print(Father.babo) # 4
print(bbb.babo)    # 4
print(Son.babo)    # 4
```

- `super().babo` : 부모 Father 의 클래스 변수를 꺼낸다 → 4 + 5 = 9
- `self.babo` (주석 처리한 줄) : Son 에 babo 가 없으면 부모에서 찾아오므로 같은 결과 9
- 자식은 부모 변수를 쓸 수 있지만 (`bbb.babo` · `Son.babo`), 부모는 자식 변수를 모른다 (`aaa.cheonje` 는 AttributeError)

### 3. PyTorch class Model (torch14_class00_iris)

torch13_random_fix 의 `nn.Sequential` 모델을 주석 처리하고 같은 구조를 class 로 만들었다.

```python
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        super().__init__()
        self.linear1 = nn.Linear(input_dim, 64)
        self.linear2 = nn.Linear(64, 32)
        self.linear3 = nn.Linear(32, 32)
        self.linear4 = nn.Linear(32, 16)
        self.linear5 = nn.Linear(16, output_dim)
        self.relu = nn.ReLU()
        self.dropout = nn.Dropout(0.2) # torch -> 0.2만큼 날리는 것 (tensor로 보면 0.8과 동일)
        print("여기까지 실행되는지 확인")

    # NotImplementedError: Module [Model] is missing the required "forward" function
    def forward(self, x):
        x = self.linear1(x)
        x = self.relu(x)
        x = self.linear2(x)
        x = self.relu(x)
        x = self.dropout(x)
        x = self.linear3(x)
        x = self.relu(x)
        x = self.linear4(x)
        x = self.linear5(x)
        return(x)

# RuntimeError: Expected all tensors to be on the same device, but got mat1 is on cuda:0, different from other tensors on cpu ...
model = Model(4, 3).to(DEVICE)
# 여기까지 실행되는지 확인
# 최종 loss : 1.5894477201072732e-06
# acc : 1.0
```

| 부분 | 의미 |
|---|---|
| `class Model(nn.Module)` | nn.Module 상속 → `parameters()` · `.to(DEVICE)` · `.eval()` 을 물려받는다 |
| `super().__init__()` | 부모 nn.Module 생성자 실행 (위 1 · 2 의 상속과 같은 구조) |
| `__init__(self, input_dim, output_dim)` | 층을 만들어 두는 곳, `Model(4, 3)` 처럼 크기를 인자로 받는다 → 객체를 만들 때 print 가 한 번 출력된다 |
| `forward(self, x)` | `model(x)` 를 부르면 자동 실행되는 순전파, 층 순서를 직접 정한다 |
| `self.relu` | 한 번 만들어서 여러 번 재사용 |
| `nn.Dropout(0.2)` | 훈련 때 노드 출력의 20 % 를 랜덤으로 0 으로 (keras `Dropout(0.2)` 와 같다), `model.eval()` 이면 꺼진다 |

| 실습 중 만난 에러 | 원인 → 해결 |
|---|---|
| `NotImplementedError: ... missing the required "forward" function` | forward 를 만들지 않음 → `def forward(self, x)` 추가 |
| `RuntimeError: Expected all tensors to be on the same device ...` | `Model(4, 3)` 만 해서 가중치는 CPU, 데이터는 GPU → `Model(4, 3).to(DEVICE)` |

- `nn.Dropout(0.2)` 주석의 0.8 은 TensorFlow 1 의 `tf.nn.dropout` 이 남길 비율 (keep_prob) 을 받았기 때문

### 4. class Model 로 회귀 · 이진 분류 · 다중 분류 (torch14_class01_california · 06_cancer · 08_wine)

iris 코드에서 데이터와 아래 부분만 바꿨다 (train_size=0.9, random_state=337, lr=0.01, 200 epoch, SEED = 333 은 그대로).

| | california (회귀) | cancer (이진 분류) | wine (다중 분류) |
|---|---|---|---|
| 데이터 | `fetch_california_housing` (20640, 8) | `load_breast_cancer` (569, 30) | `load_wine` (178, 13) |
| stratify | 없음 | `stratify=y` | `stratify=y` |
| y | `float32` + `unsqueeze(1)` | `float32` + `unsqueeze(1)` | `torch.long` |
| 모델 | `Model(8, 1)` | `Model(30, 1)` + forward 끝에 `self.sigmoid(x)` | `Model(13, 3)` |
| 손실 함수 | `nn.MSELoss()` | `nn.BCELoss()` | `nn.CrossEntropyLoss()` |
| 예측값 변환 | 없음 | `torch.round` | `torch.argmax(dim=1)` |
| 지표 | `r2_score` 0.684 | `accuracy_score` 0.965 | `accuracy_score` 1.0 |

```python
class Model(nn.Module):
    def __init__(self, input_dim, output_dim):
        ...
        self.sigmoid = nn.Sigmoid()         # cancer 만

    def forward(self, x):
        ...
        x = self.linear5(x)
        x = self.sigmoid(x)                 # cancer 만
        return x

model = Model(30, 1).to(DEVICE)
```

- cancer : 마지막 train loss 약 0.00002, test loss 0.448 → 과적합
- california r2 0.684 는 Day65 (500 epoch, Dropout 없음, test_size=0.3) 의 약 0.79 와 설정이 달라 바로 비교하기 어렵다
- `torch.round` 결과는 기울기 기록이 남아 `.detach()` 가 필요하고, `torch.argmax` 결과는 정수라 기록이 없다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `python/p05_class_init01.py` | Father · Son 상속, `__init__` 생성자, `super().__init__(name)` 실행 순서 |
| `python/p05_class_init02.py` | Son 의 `__init__` 에서 `super().babo + self.cheonje = 9`, 클래스 변수를 객체 · 클래스 이름으로 꺼내기 |
| `Pytorch/torch14_class00_iris.py` | torch13_random_fix 베이스, nn.Sequential → class Model(nn.Module) (__init__ · super().__init__() · forward · Dropout) |
| `Pytorch/torch14_class01_california.py` | torch14_class00_iris 베이스, class Model 회귀 (MSELoss · r2_score) |
| `Pytorch/torch14_class06_cancer.py` | torch14_class00_iris 베이스, class Model 이진 분류 (Sigmoid · BCELoss · round · accuracy_score) |
| `Pytorch/torch14_class08_wine.py` | torch14_class00_iris 베이스, class Model 다중 분류 load_wine (CrossEntropyLoss · argmax) |
| `docs/Day69.md` | Day69 학습 기록 신규 작성 |
| `docs/Day68.md` | 하단 nav에 Day69 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(python/ · Pytorch/ Day69) / 진행도(69일, 86%) 갱신 (수정) |

---

## 💻 핵심 개념

```
class 자식(부모):           상속 - 부모의 메서드 · 변수를 물려받는다
def __init__(self, name):   생성자 - 객체를 만들 때 자동 실행
self.name = name            인스턴스 변수 - 객체마다 따로 갖는 값
변수 = 값 (클래스 안 · 메서드 밖)  클래스 변수 - 객체 · 클래스 이름 둘 다로 꺼낸다
super().__init__(name)      부모 생성자 실행
super().babo / self.babo    부모 클래스 변수 꺼내기 (self 는 자식에 없으면 부모에서 찾는다)
```

### 파이썬 상속 ↔ PyTorch class Model

```
class Son(Father):              class Model(nn.Module):
    def __init__(self, name):       def __init__(self, input_dim, output_dim):
        super().__init__(name)          super().__init__()
                                        self.linear1 = nn.Linear(input_dim, 64) ...   층 만들기
                                    def forward(self, x):                             model(x) 때 실행
                                        x = self.linear1(x) ... return x
bbb = Son("재민")               model = Model(4, 3).to(DEVICE)
```

---

## 성과

- 상속 관계에서 자식 · 부모 생성자가 실행되는 순서를 출력으로 확인했다
- Son 클래스만 고쳐서 부모 · 자식 클래스 변수를 더해 babo + cheonje = 9 를 만들었다
- 클래스 변수를 객체 · 클래스 이름으로 꺼내며 상속으로 부모 변수를 찾아오는 것을 확인했다
- nn.Module 을 상속한 class Model 을 만들고 forward 없음 · device 불일치 에러를 해결했다
- 같은 class Model 을 인자만 바꿔 회귀 · 이진 분류 · 다중 분류 3 가지 데이터에 썼다

---

## 💡 주요 학습 포인트

1. **상속**: `class Son(Father)` 로 부모 기능을 물려받는다
2. **`__init__`**: 객체를 만들 때 자동으로 실행되는 생성자
3. **self**: 만들어진 객체 자신, `self.name` 은 인스턴스 변수
4. **super().__init__**: 자식 생성자에서 부모 생성자 실행
5. **클래스 변수**: 클래스 안 · 메서드 밖, `객체.변수` · `클래스.변수` 둘 다 가능
6. **super().babo · self.babo**: 자식 안에서 부모 클래스 변수 꺼내기, 부모는 자식 변수를 모른다
7. **class Model(nn.Module)**: `__init__` 에 층, `forward` 에 순전파 순서, 객체는 `.to(DEVICE)`
8. **nn.Dropout(0.2)**: 훈련 때만 20 % 를 끈다, `model.eval()` 에서는 꺼진다
9. **문제 유형별 변경**: 출력 크기 · Sigmoid · 손실 함수 · y 자료형 · round / argmax

---

[⬅️ Day68](Day68.md) · [🏠 전체 목차](../README.md) · [Day72 ➡️](Day72.md)
