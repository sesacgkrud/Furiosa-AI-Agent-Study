# m15_Bagging01_california.py 베이스

# [목적]
# 훈련한 모델을 파일로 저장하기 1 : joblib.dump
#   XGBRegressor 를 early stopping 으로 훈련한 뒤 joblib.dump 로 ./_save/joblib/ 에 저장한다
#   -> m19_joblib2_load.py 에서 joblib.load 로 불러오면 다시 훈련하지 않고 바로 평가 · 예측할 수 있다
#   joblib : 파이썬 객체(sklearn · XGBoost 모델, DataFrame 등)를 파일로 저장 · 불러오는 라이브러리 (sklearn 설치 시 같이 설치된다)
#
# [m15_Bagging01 과 다른 점]
#   - 모델을 Bagging 대신 XGBRegressor 로 바꾸고 하이퍼파라미터를 dict(parameters) 하나로 모았다
#   - model.set_params(**parameters, early_stopping_rounds=20) : 모델을 만든 뒤에 파라미터를 넣는 방법
#     (** 는 dict 를 키=값 인자로 풀어서 넘긴다 = XGBRegressor(**parameters) 와 같은 효과)
#   - early_stopping_rounds=20 : eval_set 의 rmse 가 20 번 연속 좋아지지 않으면 1000 번을 다 돌기 전에 멈춘다
#     -> fit 에 eval_set 이 있어야 쓸 수 있다
#     -> 이름을 early_stopping_round (s 빠짐) 처럼 틀리게 쓰면 경고만 나오고 조기 종료가 적용되지 않아 1000 번을 끝까지 돈다 (다른 사람 코드 크로스체크에서 확인)
#   - verbose=1 : 반복마다 [0] validation_0-rmse:... 형태로 eval_set 점수를 출력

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
#   joblib.dump(저장할 객체, 경로 + 파일명) : 훈련이 끝난 model 을 통째로 저장 (_save/ 는 .gitignore 라 GitHub 에는 올라가지 않는다)
#   ./_save/joblib/ 폴더가 없으면 FileNotFoundError -> 실행 위치(furiosa_study) 아래에 폴더를 먼저 만들어 둔다
path = "./_save/joblib/"
import joblib
joblib.dump(model, path + "m19_joblib1_save.joblib")
