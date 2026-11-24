# m17_Stacking_nalcoding01_cancer.py 베이스

# [목적]
# m17_Stacking_nalcoding01_cancer 의 Stacking 을 회귀 데이터 california (20640 행 · 8 컬럼, 집값) 에 적용
#   회귀라서 Classifier -> Regressor, accuracy_score -> r2_score 로 바꾸고
#   y 가 연속값이라 train_test_split 의 stratify=y 는 뺀다
#   -> 4 개 모델의 예측값(연속값) 이 새 컬럼 4 개가 되고, 그 데이터로 CatBoostRegressor 를 한 번 더 훈련한다

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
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

models = [xgb, lg, cat, rf]
train_list = []
test_list = []

for model in models:

    #3-1. 훈련
    model.fit(x_train, y_train)
    y_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    train_list.append(y_pred)
    test_list.append(y_test_pred)

    score = r2_score(y_test, y_test_pred)
    class_name = model.__class__.__name__
    print("{0} R2: {1:.4f}".format(class_name, score))

##### 모델별 R2 (for 문) #####
# XGBRegressor R2: 0.8343
# LGBMRegressor R2: 0.8313
# CatBoostRegressor R2: 0.8504
# RandomForestRegressor R2: 0.7998

x_train_new = np.array(train_list).T
print(x_train_new.shape)    # (16512, 4)

x_test_new = np.array(test_list).T
print(x_test_new.shape)     # (4128, 4)

#2-2. 모델 구성
model2 = CatBoostRegressor(verbose=0)

#3-2. 훈련
model2.fit(x_train_new, y_train)

#4. 평가, 예측
y_pred_new = model2.predict(x_test_new)
score_new = r2_score(y_test, y_pred_new)
print("Stacking Result :", score_new)
# Stacking Result : 0.7842528128994679
# -> 최종 model2(CatBoost) 의 Stacking 결과가 1단계 4 개 모델 중 최고(CatBoost 0.8504) 보다 낮다
#    train_list 는 x_train 으로 훈련한 모델이 같은 x_train 을 예측한 값이라 실제보다 너무 잘 맞는다
#    model2 가 이 "너무 잘 맞는" 컬럼을 믿고 배워서, 처음 보는 x_test 예측값(test_list) 에서는 점수가 떨어진다