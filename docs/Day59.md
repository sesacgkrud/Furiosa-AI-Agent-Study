# Day59 - 모델 저장 · 불러오기 (joblib · pickle · XGBoost save_model) & 상관계수 (df.corr · seaborn heatmap)

**학습 기간:** 2026-11-25 (결석으로 2026-11-26 실습)

> 훈련이 끝난 XGBRegressor (california, early stopping) 를 **joblib** · **pickle** · **XGBoost 자체 `save_model`** 세 가지 방법으로 `./_save/` 에 저장하고, 다른 파일에서 불러와 다시 훈련하지 않고 평가해 같은 점수(0.8140) 가 나오는 것을 확인했다 (m19 ~ m21).
>
> 모델뿐 아니라 iris DataFrame 같은 데이터도 joblib · pickle 로 저장 · 불러올 수 있고, 불러온 df 로 컬럼끼리의 **상관계수** (`df.corr()`) 를 구해 **seaborn heatmap** 으로 그렸다 (m22). 직접 만든 작은 데이터로 상관계수 1 · -1 · 0 의 의미를 확인했다.
>
> 다른 사람 코드와 크로스체크해서 `with open(...)` 저장 방법, `.json` 확장자, `early_stopping_rounds` 오타 주의를 주석으로 추가했다.

---

## 🎯 한눈에 보기

| 파일 | 저장 방법 | 저장 파일 | 불러온 뒤 r2 |
|---|---|---|---|
| m19 | `joblib.dump` / `joblib.load` | `_save/joblib/m19_joblib1_save.joblib` | 0.8140 |
| m20 | `pickle.dump` / `pickle.load` | `_save/pickle/m20_pickle1_save.pickle` | 0.8140 |
| m21 | `model.save_model` / `model.load_model` | `_save/xgb/m21_xgb1_save.dat` | 0.8140 |
| m22 | `joblib.dump` · `pickle.dump` (DataFrame) | `m22_상관계수1.joblib` · `.pickle` | - |

- 저장 파일 이름의 앞머리를 `ml19_` → `m19_` 처럼 파이썬 파일 이름과 맞췄다
- `_save/` 는 .gitignore 라 GitHub 에는 코드만 올라간다

---

## 📖 핵심 학습 내용

### 1. joblib 저장 · 불러오기 (m19_joblib1_save · m19_joblib2_load)

```python
model = XGBRegressor()
model.set_params(**parameters, early_stopping_rounds=20)
model.fit(x_train, y_train,
          eval_set=[(x_test, y_test)],
          verbose=1)
# 최종 점수:  0.8139730805712505

path = "./_save/joblib/"
import joblib
joblib.dump(model, path + "m19_joblib1_save.joblib")      # 저장
```

```python
# m19_joblib2_load.py - 데이터는 저장할 때와 똑같이 나누고(random_state=333) 모델만 불러온다
model = joblib.load(path + "m19_joblib1_save.joblib")      # fit 없이 바로
print(model.score(x_test, y_test))                         # 0.8139730805712505
```

- `set_params(**parameters, ...)` : 모델을 만든 뒤 dict 를 풀어서 파라미터를 넣는다 (`XGBRegressor(**parameters)` 와 같은 효과)
- `early_stopping_rounds=20` : eval_set 점수가 20 번 연속 좋아지지 않으면 멈춘다. 크로스체크한 코드의 `early_stopping_round` (s 빠짐) 는 경고만 나오고 1000 번을 끝까지 돌아 조기 종료가 적용되지 않았다
- 불러온 모델의 점수가 저장한 모델과 같다 → 훈련된 트리까지 그대로 복원된다

### 2. pickle 저장 · 불러오기 (m20_pickle1_save · m20_pickle2_load)

```python
import pickle
pickle.dump(model, open(path + "m20_pickle1_save.pickle", "wb"))   # wb = write binary
model = pickle.load(open(path + "m20_pickle1_save.pickle", "rb"))  # rb = read binary

# 크로스체크에서 추가 - with 문은 끝나면 파일을 자동으로 닫는다
with open(path + "m20_pickle1_save.pickle", "wb") as f:
    pickle.dump(model, f)
```

- pickle 은 파이썬 기본 라이브러리, 경로 대신 `open()` 으로 연 파일 객체를 넘긴다
- joblib 은 numpy 배열이 큰 객체(sklearn 모델 등) 저장에 효율적

### 3. XGBoost 자체 저장 (m21_xgb1_save · m21_xgb2_load)

```python
path = "./_save/xgb/"
model.save_model(path + "m21_xgb1_save.dat")

# m21_xgb2_load.py
model = XGBRegressor()                          # 빈 모델을 먼저 만들고
model.load_model(path + "m21_xgb1_save.dat")    # 트리 · 파라미터를 채운다
```

- joblib · pickle 은 파이썬 객체를 통째로, `save_model` 은 XGBoost 가 직접 모델 구조를 파일로 쓴다
- xgboost 3.2 는 확장자로 형식을 고른다 : `.json` (텍스트) / `.ubj` (UBJSON). `.dat` 은 경고를 띄우고 UBJSON 으로 저장 · 불러온다 → `warnings.filterwarnings('ignore')` 로 숨김
- 크로스체크 코드처럼 `.json` 으로 저장하면 경고 없이 저장된다

### 4. 상관계수 (m22_correlation1 ~ 3)

```python
datasets = load_iris()
df = pd.DataFrame(x, columns=datasets.feature_names)
df['target'] = y
joblib.dump(df, path + "m22_상관계수1.joblib")     # 데이터(DataFrame) 도 저장 가능

# m22_correlation2_joblib_load.py
df = joblib.load(path + "m22_상관계수1.joblib")
print(df.corr())

import matplotlib.pyplot as plt
import seaborn as sns
sns.heatmap(data=df.corr(), square=True, annot=True, cbar=True)
plt.show()
```

| (iris) | sepal length | sepal width | petal length | petal width | target |
|---|---|---|---|---|---|
| target | 0.7826 | -0.4267 | 0.9490 | 0.9565 | 1.0000 |

- `df.corr()` : 컬럼 두 개씩의 피어슨 상관계수 (-1 ~ 1). target 과는 petal width · petal length 가 가장 강한 양의 상관
- petal length · petal width 끼리도 0.963 → 거의 같이 움직인다
- `annot=True` 칸 안 숫자, `square=True` 정사각형 칸, `cbar=True` 색 막대

```python
# m22_correlation3.py
df = pd.DataFrame({'X1': [1,2,3,4,5],
                   'X2': [5,4,3,2,1],
                   'X3': [-1000, 50, 7, 100, -1100],
                   'Y': [2,3,4,5,6]})
# X1 · Y =  1.0    (같이 커진다)
# X2 · Y = -1.0    (반대로 움직인다)
# X3 · Y = -0.039  (직선 관계 없음)
```

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `ml/m19_joblib1_save.py` | XGBRegressor (set_params · early_stopping_rounds) 훈련 후 joblib.dump 저장 |
| `ml/m19_joblib2_load.py` | joblib.load 로 불러와 훈련 없이 평가 |
| `ml/m20_pickle1_save.py` | pickle.dump(model, open(..., "wb")) 저장 |
| `ml/m20_pickle2_load.py` | pickle.load(open(..., "rb")) 불러오기 |
| `ml/m21_xgb1_save.py` | XGBoost model.save_model 저장 (.dat → UBJSON) |
| `ml/m21_xgb2_load.py` | 빈 XGBRegressor() + model.load_model 불러오기 |
| `ml/m22_correlation1_joblib_save.py` | iris DataFrame + target 컬럼을 joblib · pickle 로 저장 |
| `ml/m22_correlation2_joblib_load.py` | 불러온 df 의 df.corr() + seaborn heatmap |
| `ml/m22_correlation3.py` | 직접 만든 데이터로 상관계수 1 · -1 · 0 확인 |
| `docs/Day59.md` | Day59 학습 기록 신규 작성 |
| `docs/Day58.md` | 하단 nav에 Day59 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(ml/ Day59) / 진행도(59일, 74%) 갱신 (수정) |

---

## 💻 핵심 개념

### 저장 · 불러오기 3 가지

```
joblib : joblib.dump(model, 경로)              / model = joblib.load(경로)
pickle : pickle.dump(model, open(경로, "wb"))  / model = pickle.load(open(경로, "rb"))
xgb    : model.save_model(경로)                / model = XGBRegressor(); model.load_model(경로)
-> 불러온 모델은 fit 없이 score · predict, 데이터는 저장할 때와 같은 방식으로 나눠야 같은 점수
```

### 상관계수

```
df.corr()       : 컬럼끼리 피어슨 상관계수 표 (-1 ~ 1)
 1 에 가까움    : 같이 커진다 (양의 상관)
-1 에 가까움    : 하나가 커지면 하나는 작아진다 (음의 상관)
 0 에 가까움    : 직선 관계 없음
sns.heatmap(data=df.corr(), square=True, annot=True, cbar=True); plt.show()
```

---

## 성과

- 훈련한 모델을 joblib · pickle · XGBoost save_model 로 저장하고, 불러와서 같은 점수가 나오는 것을 확인했다
- 모델뿐 아니라 DataFrame 도 같은 방법으로 저장 · 불러오기 했다
- 상관계수 표와 히트맵으로 iris 에서 target 과 관계가 큰 컬럼을 확인했다
- 다른 사람 코드와 크로스체크해 with open · .json · 파라미터 이름 오타를 확인했다

---

## 💡 주요 학습 포인트

1. **joblib**: `joblib.dump(객체, 경로)` / `joblib.load(경로)`
2. **pickle**: 파일 객체를 넘긴다, `"wb"` 저장 / `"rb"` 불러오기, `with open(...) as f:`
3. **save_model · load_model**: XGBoost 자체 저장, 빈 모델을 만든 뒤 load_model
4. **확장자**: xgboost 3.2 는 `.json` · `.ubj`, 그 외는 UBJSON 으로 저장하고 경고
5. **set_params(\*\*dict)**: 만든 모델에 파라미터를 나중에 넣기
6. **early_stopping_rounds**: 이름이 틀리면 경고만 나오고 적용되지 않는다
7. **df.corr()**: 컬럼끼리 상관계수, target 과의 관계 확인
8. **seaborn heatmap**: `annot` · `square` · `cbar`, 그리기는 `plt.show()`

---

[⬅️ Day58](Day58.md) · [🏠 전체 목차](../README.md) · [Day62 ➡️](Day62.md)
