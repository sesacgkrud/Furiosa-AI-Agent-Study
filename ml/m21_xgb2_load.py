# m20_pickle2_load.py 베이스

# [목적]
# 저장한 모델 불러오기 3 : XGBoost 자체 불러오기 model.load_model
#   joblib.load · pickle.load 는 모델 객체를 통째로 돌려주지만,
#   load_model 은 먼저 빈 XGBRegressor() 를 만들고 그 안에 저장해 둔 트리 · 파라미터를 채워 넣는다
#   -> m21_xgb1_save.py 가 저장한 m21_xgb1_save.dat 을 불러와 훈련 없이 평가한다
#   -> .dat 은 xgboost 가 모르는 확장자라 "Unknown file format: dat. Using UBJSON as a guess" 경고가 나오지만 정상적으로 불러온다
#      (.json 으로 저장했다면 load_model 도 .json 파일명으로 불러온다)

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from xgboost import XGBRegressor
import pickle

# 1. 데이터
x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=333,
    # stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)


# 2. 모델
path = "./_save/xgb/"

model = XGBRegressor()                          # 빈 모델을 먼저 만들고
model.load_model(path + "m21_xgb1_save.dat")    # 저장한 트리 · 파라미터를 채운다
# model.load_model(path + "m21_xgb1_save.json")

# 3. 훈련

# 4. 평가, 예측
result = model.score(x_test, y_test)
print('최종 점수: ', result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print('r2: ', r2)

# XGBRegressor (불러온 모델)
# 최종 점수:  0.8139730805712505
# r2:  0.8139730805712505
