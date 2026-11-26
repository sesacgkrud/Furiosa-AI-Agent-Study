# m19_joblib1_save.py 베이스

# [목적]
# 저장한 모델 불러오기 1 : joblib.load
#   m19_joblib1_save.py 가 저장한 m19_joblib1_save.joblib 을 불러와 훈련(fit) 없이 바로 평가 · 예측한다
#   -> 데이터는 저장할 때와 똑같이 나눠야(random_state=333) 같은 x_test 로 같은 점수가 나온다
#   -> 저장 파일과 같은 점수가 나오면 훈련된 가중치(트리)까지 그대로 저장 · 복원된 것

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor
from xgboost import XGBRegressor
import joblib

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
#   모델 구성 · 파라미터 대신 저장한 파일을 불러온다 (XGBRegressor 객체가 그대로 돌아온다)
path = "./_save/joblib/"
model = joblib.load(path + "m19_joblib1_save.joblib")

# 3. 훈련
#   불러온 모델은 이미 훈련된 상태라 fit 하지 않는다

# 4. 평가, 예측
result = model.score(x_test, y_test)
print('최종 점수: ', result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print('r2: ', r2)

# XGBRegressor (불러온 모델)
# 최종 점수:  0.8139730805712505
# r2:  0.8139730805712505
# -> m19_joblib1_save.py 의 결과와 똑같다
