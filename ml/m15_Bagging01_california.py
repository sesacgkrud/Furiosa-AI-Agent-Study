# [목적]
# Bagging (Bootstrap Aggregating) 앙상블 : 같은 종류의 모델 여러 개를 데이터를 다르게 뽑아 훈련하고 예측을 평균
#   california 집값 회귀 데이터로 DecisionTreeRegressor 하나와 BaggingRegressor 를 비교한다
#
# [BaggingRegressor 인자]
#   첫 번째 인자 (estimator) : 여러 개 만들 기본 모델 (DecisionTreeRegressor / RandomForestRegressor 로 바꿔 가며 실험)
#   n_estimators=10          : 기본 모델을 10 개 만든다
#   max_samples=0.8          : 모델 하나마다 train 의 80% 를 뽑아서 훈련
#   bootstrap=True (default) : 뽑을 때 중복 허용 (같은 행이 여러 번 뽑힐 수 있다)
#   bootstrap=False          : 중복 없이 뽑는다
#   random_state=333         : 뽑는 순서와 기본 모델의 random_state 를 고정 -> 실행해도 같은 결과
#   n_jobs=-1                : CPU 코어를 모두 써서 병렬로 훈련
#   -> 회귀는 10 개 모델 예측값의 평균이 최종 예측, model.score 는 r2
#
# [흐름]
#   train_test_split (회귀라 stratify 는 주석) -> MinMaxScaler -> 모델 바꿔 가며 fit -> score / r2_score 기록

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor

#1. 데이터
x, y = fetch_california_housing(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=444,
    # stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델 구성
# model = DecisionTreeRegressor()
model = BaggingRegressor(
    # DecisionTreeRegressor(),
    RandomForestRegressor(),
    n_estimators=10,
    random_state=333,
    n_jobs=-1,
    max_samples=0.8,
    # bootstrap=True,     # default, 중복 허용O
    bootstrap=False,  # 중복 허용X
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print("최종 점수 :", result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print("r2 :", r2)

########### DecisionTreeRegressor 단독 ###########
# 최종 점수 : 0.5988196223129036
# r2 : 0.5988196223129036

##### BaggingRegressor(DecisionTreeRegressor, bootstrap=True) #####
# 최종 점수 : 0.7730051619658873
# r2 : 0.7730051619658873

##### BaggingRegressor(DecisionTreeRegressor, bootstrap=False) #####
# 최종 점수 : 0.778049689012927
# r2 : 0.778049689012927

##### BaggingRegressor(RandomForestRegressor, bootstrap=False) #####   <- 지금 코드
# 최종 점수 : 0.8003352482549739
# r2 : 0.8003352482549739