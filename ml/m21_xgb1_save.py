# m20_pickle1_save.py 베이스

# [목적]
# 훈련한 모델을 파일로 저장하기 3 : XGBoost 자체 저장 model.save_model
#   joblib · pickle 은 파이썬 객체를 통째로 저장하지만, save_model 은 XGBoost 가 직접 트리 구조 · 파라미터를 파일로 쓴다
#   -> m21_xgb2_load.py 에서 빈 XGBRegressor() 를 만든 뒤 model.load_model 로 불러온다
#   -> XGBoost 버전이 달라져도 읽을 수 있어서 XGBoost 공식 문서에서 권장하는 저장 방법
#
# [확장자]
#   - xgboost 3.2 는 확장자로 저장 형식을 고른다 : .json (사람이 읽을 수 있는 텍스트) / .ubj (UBJSON 바이너리)
#   - .dat 처럼 다른 확장자를 주면 "Saving model in the UBJSON format as default" 경고를 띄우고 UBJSON 으로 저장한다
#     -> warnings.filterwarnings('ignore') 로 이 경고를 숨긴 것, 저장 · 불러오기 결과는 같다
#   - (크로스체크에서 추가) 확장자를 .json 으로 주면 경고 없이 저장되고, 메모장으로 열어 트리 구조를 볼 수 있다

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from xgboost import XGBRegressor
import warnings
warnings.filterwarnings('ignore')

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


# 5. 모델 저장 - XGBoost 모델 객체의 메서드라 import 가 필요 없다
path = "./_save/xgb/"
model.save_model(path + "m21_xgb1_save.dat")
# model.save_model(path + "m21_xgb1_save.json")     # (크로스체크에서 추가) .json 으로 저장하면 경고가 나오지 않는다
