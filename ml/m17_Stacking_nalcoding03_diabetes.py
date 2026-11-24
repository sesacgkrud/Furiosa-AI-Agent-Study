# m17_Stacking_nalcoding02_california.py 베이스

# [목적]
# m17_Stacking_nalcoding02_california 와 같은 Stacking 을 diabetes (442 행 · 10 컬럼, 당뇨 진행 정도) 에 적용
#   -> 02 와 코드는 같고 데이터만 load_diabetes 로 바꿨다

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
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
# XGBRegressor R2: 0.3234
# LGBMRegressor R2: 0.4832
# CatBoostRegressor R2: 0.5003
# RandomForestRegressor R2: 0.5297

x_train_new = np.array(train_list).T
print(x_train_new.shape)    # (353, 4)

x_test_new = np.array(test_list).T
print(x_test_new.shape)     # (89, 4)

#2-2. 모델 구성
model2 = CatBoostRegressor(verbose=0)

#3-2. 훈련
model2.fit(x_train_new, y_train)

#4. 평가, 예측
y_pred_new = model2.predict(x_test_new)
score_new = r2_score(y_test, y_pred_new)
print("Stacking Result :", score_new)
# Stacking Result : 0.4072868519238234
# -> 최종 model2(CatBoost) 의 Stacking 결과가 1단계 4 개 모델 중 최고(RF 0.5297) 보다 낮다
#    데이터가 442 행으로 적어서 train 예측값이 더 과하게 잘 맞는다