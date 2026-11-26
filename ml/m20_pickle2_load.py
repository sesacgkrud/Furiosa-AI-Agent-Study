# m19_joblib2_load.py 베이스

# [목적]
# 저장한 모델 불러오기 2 : pickle.load
#   m20_pickle1_save.py 가 저장한 m20_pickle1_save.pickle 을 open(경로, "rb") 로 열어 불러온 뒤 훈련 없이 평가한다
#   -> joblib 으로 저장 · 불러온 m19 와 같은 점수가 나온다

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
path = "./_save/pickle/"
model = pickle.load(open(path + "m20_pickle1_save.pickle", "rb"))   # "rb" = read binary

# (크로스체크에서 추가) with 문으로 불러오기 - 다 읽으면 파일이 자동으로 닫힌다
# with open(path + "m20_pickle1_save.pickle", "rb") as f:
#     model = pickle.load(f)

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
