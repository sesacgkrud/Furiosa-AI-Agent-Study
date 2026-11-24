# m18_Stacking01_cancer.py 베이스

# [목적]
# m18_Stacking01_cancer 의 StackingClassifier 를 회귀 데이터 california (20640 행 · 8 컬럼, 집값) 에 적용
#   회귀라서 Classifier -> Regressor (StackingClassifier -> StackingRegressor), accuracy_score -> r2_score
#   y 가 연속값이라 train_test_split 의 stratify=y 는 뺀다

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

#1. 데이터
x, y = fetch_california_housing(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=444,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2-1. 모델 구성
xgb = XGBRegressor()
lg = LGBMRegressor(verbose=-1)
cat = CatBoostRegressor(verbose=0)
rf = RandomForestRegressor()

model = StackingRegressor(
    estimators=[("XGB", xgb), ("LG", lg), ("CAT", cat), ("rf", rf)],
    final_estimator=CatBoostRegressor(verbose=0),
    n_jobs=-1,
    cv=5,
)

#3-2. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
y_pred = model.predict(x_test)
score_new = r2_score(y_test, y_pred)
print("Stacking Result :", score_new)
# Stacking Result : 0.8501605674028875
# -> m17_Stacking_nalcoding02_california (직접 구현) 0.7843 보다 높고, 1단계 최고(CatBoost 0.8504) 와 비슷하다
#    StackingRegressor 는 cv=5 로 train 을 5 조각으로 나눠, 각 모델이 "훈련에 안 쓴 조각" 을 예측한 값으로 새 컬럼을 만든다
#    -> m17 처럼 이미 본 x_train 을 예측한 값(너무 잘 맞는 값) 을 쓰지 않아서 final_estimator 가 덜 속는다