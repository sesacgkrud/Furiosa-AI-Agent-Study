# m19_joblib1_save.py 베이스

# [목적]
# 훈련한 모델을 파일로 저장하기 2 : pickle.dump
#   m19 와 같은 XGBRegressor 를 joblib 대신 파이썬 기본 라이브러리 pickle 로 ./_save/pickle/ 에 저장한다
#   -> m20_pickle2_load.py 에서 pickle.load 로 불러온다
#
# [joblib 과 다른 점]
#   - pickle 은 파이썬에 기본으로 들어 있어 설치가 필요 없다
#   - 경로 문자열이 아니라 open(경로, "wb") 로 연 파일 객체를 넘긴다
#     "wb" = write binary (바이너리 쓰기), 불러올 때는 "rb" = read binary
#   - joblib 은 numpy 배열이 큰 객체를 저장할 때 더 효율적이고, pickle 은 일반 파이썬 객체 저장용

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from xgboost import XGBRegressor

# 1. 데이터
x, y = fetch_california_housing(return_X_y=True)

x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=333,
    # stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

# 2. 모델 구성
parameters = {'n_estimators' : 1000,
              'learning_rate' : 0.1, 
              'max_depth' : 5,
              'gamma' : 1,
              'min_child_weight' : 1,
              'subsample' : 1,
              'colsample_bytree' : 1,
              'colsample_bylevel' : 1,
              'colsample_bynode' : 1,
              'reg_alpha' : 0,
              'reg_lambda' : 0,
              'random_state' : 3377,
              # 'verbose' : 0,
              }


# model = XGBRegressor(**parameters)

model = XGBRegressor()
model.set_params(**parameters, early_stopping_rounds=20)

# 3. 훈련
model.fit(x_train, y_train,
          eval_set=[(x_test, y_test)],
          verbose=1
          )

# 4. 평가, 예측
result = model.score(x_test, y_test)
print('최종 점수: ', result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print('r2: ', r2)

# XGBRegressor
# 최종 점수:  0.8139730805712505
# r2:  0.8139730805712505


# 5. 모델 저장
path = "./_save/pickle/"
import pickle
pickle.dump(model, open(path + "m20_pickle1_save.pickle", "wb"))

# (크로스체크에서 추가) with 문으로 쓰면 저장이 끝난 뒤 파일이 자동으로 닫힌다 (open 만 쓰면 파일을 직접 닫지 않는다)
# with open(path + "m20_pickle1_save.pickle", "wb") as f:
#     pickle.dump(model, f)
