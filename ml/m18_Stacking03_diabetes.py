# m18_Stacking02_california.py 베이스

# [목적]
# m18_Stacking02_california 와 같은 StackingRegressor 를 diabetes (442 행 · 10 컬럼, 당뇨 진행 정도) 에 적용
#   -> 02 와 코드는 같고 데이터만 load_diabetes 로 바꿨다

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor, StackingRegressor
from xgboost import XGBRegressor
from lightgbm import LGBMRegressor
from catboost import CatBoostRegressor

#1. 데이터
x, y = load_diabetes(return_X_y=True)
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
# Stacking Result : 0.3932567123486561
# -> 실행마다 크게 달라진다 (4 번 실행 : 0.3933 / 0.3314 / 0.3752 / 0.3238)
#    RandomForestRegressor 에 random_state 가 없고, 데이터가 353 행(train) 으로 적어 작은 차이에도 흔들린다
# -> california 와 달리 m17_Stacking_nalcoding03_diabetes (직접 구현) 0.4073 · 1단계 최고(RF 0.5297) 보다 낮다
#    데이터가 적으면 cv=5 의 각 조각 모델이 train 의 80% 로만 훈련되어 1단계 예측 자체가 약해지고,
#    final_estimator CatBoost 도 컬럼 4 개 · 353 행에 과적합되기 쉽다