# Day58 - 앙상블 Bagging (BaggingRegressor · bootstrap) & Voting (hard · soft, XGBoost · LightGBM · CatBoost · RandomForest) & Stacking (for 문 직접 구현 · StackingClassifier)

**학습 기간:** 2026-11-24

> 같은 모델 여러 개를 데이터를 다르게 뽑아 훈련하는 **Bagging** 을 `BaggingRegressor` / `BaggingClassifier` 로 california · diabetes · cancer 에 적용하고, 기본 모델(DecisionTree · RandomForest) 과 `bootstrap` (중복 허용 여부) 을 바꿔 비교했다 (m15).
>
> 서로 다른 모델 4 개(XGBoost · RandomForest · CatBoost · LightGBM) 의 예측을 합치는 **Voting** 을 `VotingClassifier` (hard · soft) / `VotingRegressor` 로 실습했다 (m16). LightGBM · CatBoost 를 처음 설치해 썼다.
>
> 모델들의 예측값을 새 컬럼으로 만들어 다시 모델을 훈련하는 **Stacking** 을 for 문으로 직접 구현하고 (m17), sklearn `StackingClassifier` / `StackingRegressor` (`final_estimator`, `cv=5`) 로 같은 일을 해서 결과를 비교했다 (m18).
>
> Day56 의 m11 · m14 XOR 파일은 출력 문구(`model.score :`, `acc :`) 형식을 맞췄다.

---

## 🎯 한눈에 보기

| 앙상블 | california (r2) | diabetes (r2) | cancer (acc) |
|---|---|---|---|
| DecisionTree 단독 | 0.5988 | 0.0912 | 0.9386 |
| Bagging(DT) bootstrap=True | 0.7730 | 0.5041 | 0.9123 |
| Bagging(DT) bootstrap=False | 0.7780 | 0.3949 | 0.9561 |
| Bagging(RF) bootstrap=False | 0.8003 | 0.5278 | 0.9386 |
| Voting (XGB · RF · CAT · LG) | 0.8416 | 0.4963 | hard 0.9561 / soft 0.9649 |
| Stacking 직접 구현 (m17) | 0.7843 | 0.4073 | 0.9386 |
| StackingClassifier · Regressor (m18, cv=5) | 0.8502 | 0.3933 | 0.9561 |

- RandomForest 에 random_state 가 없어서 RF 가 들어간 결과는 실행마다 조금씩 달라진다

---

## 📖 핵심 학습 내용

### 1. Bagging (m15_Bagging01 ~ 03)

```python
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor

model = BaggingRegressor(
    # DecisionTreeRegressor(),
    RandomForestRegressor(),     # 여러 개 만들 기본 모델
    n_estimators=10,             # 기본 모델 10 개
    random_state=333,
    n_jobs=-1,
    max_samples=0.8,             # 모델 하나마다 train 의 80% 를 뽑아 훈련
    # bootstrap=True,            # default, 중복 허용O
    bootstrap=False,             # 중복 허용X
)
model.fit(x_train, y_train)
print(model.score(x_test, y_test))   # 회귀 : r2 (10 개 예측의 평균)
```

- **Bagging (Bootstrap Aggregating)** : 같은 모델 여러 개를 데이터를 다르게 뽑아 훈련하고 예측을 합친다 (회귀 = 평균, 분류 = 투표)
- california : DecisionTree 하나 0.5988 → Bagging 0.77 대 → 기본 모델을 RandomForest 로 바꾸면 0.8003
- diabetes (442 행) : 트리 하나는 0.09 로 과적합이 심하고, Bagging 으로 0.50 까지 오른다. california 와 반대로 bootstrap=True 가 더 높았다 (데이터가 적을 때 중복 없이 80% 를 뽑으면 트리들이 비슷한 데이터를 봐서 다양성이 떨어진다)
- cancer : 분류라서 `BaggingClassifier` · `DecisionTreeClassifier` · `RandomForestClassifier` + `stratify=y`. test 114 개라 모델 간 차이는 2 ~ 5 개 → Bagging 이 단독 트리보다 확실히 좋다고 보기는 어렵다

### 2. Voting (m16_Voting01 ~ 03)

```python
# pip install lightgbm
# pip install catboost
from sklearn.ensemble import VotingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

xgb = XGBClassifier()
lg = LGBMClassifier()
rf = RandomForestClassifier()
cat = CatBoostClassifier()

model = VotingClassifier(
    estimators=[("XGB", xgb), ("RF", rf), ("CAT", cat), ("LG", lg)],
    voting="hard", # default
    # voting="soft",
)
# hard 0.9561 / soft 0.9649
```

- **Voting** : 서로 다른 종류의 모델 여러 개의 예측을 합친다 (Bagging 은 같은 모델 여러 개)
- `voting="hard"` : 각 모델이 고른 클래스의 다수결 / `voting="soft"` : 각 모델의 확률(predict_proba) 평균 → cancer 에서 soft 가 더 높았다
- **LightGBM · CatBoost** : XGBoost 와 같은 부스팅 계열 모델, pip 로 설치해서 사용
- 회귀(california · diabetes) 는 `VotingRegressor` : 4 개 예측값의 평균, hard / soft 옵션이 없다
- 회귀 데이터에 `stratify=y` 를 쓰면 y 가 연속값이라 `The least populated classes in y have only 1 member` 에러

### 3. Stacking 직접 구현 (m17_Stacking_nalcoding01 ~ 03)

```python
lg = LGBMClassifier(verbose=-1)      # LightGBM 로그 끄기
cat = CatBoostClassifier(verbose=0)  # CatBoost 1000 번 반복 로그 끄기

models = [xgb, lg, cat, rf]
train_list = []
test_list = []

for model in models:
    model.fit(x_train, y_train)
    y_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    train_list.append(y_pred)
    test_list.append(y_test_pred)

    score = accuracy_score(y_test, y_test_pred)
    class_name = model.__class__.__name__
    print("{0} ACC: {1:.4f}".format(class_name, score))

x_train_new = np.array(train_list).T   # (455, 4) : 모델 4 개의 예측값 = 새 컬럼 4 개
x_test_new = np.array(test_list).T     # (114, 4)

model2 = CatBoostClassifier(verbose=0)
model2.fit(x_train_new, y_train)
y_pred_new = model2.predict(x_test_new)
print("Stacking Result :", accuracy_score(y_test, y_pred_new))   # 0.9386
```

- **Stacking** : 여러 모델의 예측값으로 컬럼을 구성해 새로운 데이터셋을 만들고, 그 데이터로 모델(model2) 을 한 번 더 훈련한다
- `np.array(train_list)` 는 (모델 4, 행 455) → `.T` 로 (455, 4)
- `verbose=-1` (LightGBM) · `verbose=0` (CatBoost) : 로그가 수천 줄 찍혀 모델별 점수가 묻히는 것을 막는다
- 결과는 1단계 최고 단일 모델보다 낮았다 (california 0.7843 < CatBoost 0.8504, diabetes 0.4073 < RF 0.5297) → train_list 가 이미 본 x_train 을 예측한 값이라 너무 잘 맞아서, model2 가 그 값을 과하게 믿는다

### 4. StackingClassifier · StackingRegressor (m18_Stacking01 ~ 03)

```python
from sklearn.ensemble import StackingClassifier

model = StackingClassifier(
    estimators=[("XGB", xgb), ("LG", lg), ("CAT", cat), ("rf", rf)],
    final_estimator=CatBoostClassifier(verbose=0),   # 2단계 모델 (m17 의 model2)
    n_jobs=-1,
    cv=5,
)
model.fit(x_train, y_train)
# cancer 0.9561 / california 0.8502 (StackingRegressor) / diabetes 0.3933
```

- `final_estimator` : 1단계 예측값으로 다시 훈련하는 모델
- `cv=5` : train 을 5 조각으로 나눠 각 모델이 훈련에 안 쓴 조각을 예측한 값으로 새 컬럼을 만든다 → m17 의 "너무 잘 맞는 값" 문제가 줄어 california 는 0.7843 → 0.8502
- diabetes 는 train 353 행이라 조각 모델이 80% 로만 훈련되어 오히려 낮았고, 실행마다 0.32 ~ 0.39 로 크게 흔들렸다

---

## 📂 학습 파일

| 파일 | 내용 |
|---|---|
| `ml/m15_Bagging01_california.py` | BaggingRegressor (DecisionTree · RandomForest, bootstrap True · False) california 비교 |
| `ml/m15_Bagging02_diabetes.py` | 같은 Bagging 실험을 diabetes 에 적용 + california 와 비교표 |
| `ml/m15_Bagging03_cancor.py` | BaggingClassifier 로 cancer 분류 (stratify=y) + 3 개 데이터 비교표 |
| `ml/m16_Voting01_cancer.py` | VotingClassifier (XGB · RF · CatBoost · LightGBM) hard · soft 비교 |
| `ml/m16_Voting02_california.py` | VotingRegressor 로 california 회귀 |
| `ml/m16_Voting03_diabetes.py` | VotingRegressor 로 diabetes 회귀 |
| `ml/m17_Stacking_nalcoding01_cancer.py` | for 문으로 Stacking 직접 구현 (예측값 → 새 컬럼 → CatBoost 재훈련) |
| `ml/m17_Stacking_nalcoding02_california.py` | 직접 구현 Stacking 회귀 (california) |
| `ml/m17_Stacking_nalcoding03_diabetes.py` | 직접 구현 Stacking 회귀 (diabetes) |
| `ml/m18_Stacking01_cancer.py` | StackingClassifier (final_estimator CatBoost, cv=5) |
| `ml/m18_Stacking02_california.py` | StackingRegressor (california) |
| `ml/m18_Stacking03_diabetes.py` | StackingRegressor (diabetes) |
| `ml/m11_1_and.py` ~ `ml/m14_5_xor_resolved2.py` | 출력 문구 형식 맞춤 `model.score :` · `acc :` (수정) |
| `.gitignore` | CatBoost 훈련 기록 폴더 `catboost_info/` 추가 (수정) |
| `docs/Day58.md` | Day58 학습 기록 신규 작성 |
| `docs/Day57.md` | 하단 nav에 Day58 링크 추가 (수정) |
| `README.md` | 학습 일지 / 디렉토리 구조(ml/ Day58) / 진행도(58일, 73%) 갱신 (수정) |

---

## 💻 핵심 개념

### 앙상블 3 가지

```
Bagging  : 같은 모델 × 여러 개, 데이터를 다르게 뽑아 훈련 -> 평균 / 투표
           BaggingRegressor(estimator, n_estimators, max_samples, bootstrap)
Voting   : 다른 모델 × 여러 개 -> 투표 (hard : 다수결 / soft : 확률 평균) · 회귀는 평균
           VotingClassifier(estimators=[(이름, 모델), ...], voting="hard")
Stacking : 다른 모델 × 여러 개의 예측값 -> 새 컬럼 -> 2단계 모델이 다시 훈련
           StackingClassifier(estimators=[...], final_estimator=모델, cv=5)
```

### 분류 ↔ 회귀

```
분류 : XGBClassifier · LGBMClassifier · CatBoostClassifier · RandomForestClassifier
       accuracy_score, stratify=y
회귀 : XGBRegressor · LGBMRegressor · CatBoostRegressor · RandomForestRegressor
       r2_score, stratify 없음 (연속값이면 에러)
```

---

## 성과

- Bagging 의 기본 모델 · bootstrap 설정을 바꿔 가며 데이터 크기에 따라 결과가 달라지는 것을 확인했다
- LightGBM · CatBoost 를 설치해 XGBoost · RandomForest 와 함께 Voting (hard · soft) 앙상블을 만들었다
- Stacking 을 for 문으로 직접 구현하고 StackingClassifier · StackingRegressor 결과와 비교해 cv 의 역할을 확인했다

---

## 💡 주요 학습 포인트

1. **Bagging**: 같은 모델 여러 개 + 데이터 다르게 뽑기, `n_estimators` · `max_samples`
2. **bootstrap**: True = 중복 허용 (default) / False = 중복 없이
3. **Voting**: 다른 모델 여러 개의 예측을 합치기, `estimators=[(이름, 모델)]`
4. **hard · soft**: 다수결 vs 확률 평균, 회귀(VotingRegressor) 는 평균만
5. **LightGBM · CatBoost**: 부스팅 계열 모델, `verbose=-1` / `verbose=0` 으로 로그 끄기
6. **Stacking**: 예측값을 새 컬럼으로 → 2단계 모델 재훈련, `np.array(list).T`
7. **StackingClassifier**: `final_estimator` 가 2단계 모델, `cv=5` 로 안 본 조각 예측값 사용
8. **분류 vs 회귀**: Classifier / Regressor, accuracy / r2, stratify 는 분류에서만

---

[⬅️ Day57](Day57.md) · [🏠 전체 목차](../README.md) · [Day59 ➡️](Day59.md)
