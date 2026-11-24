# m16_Voting02_california.py 베이스

# [목적]
# m16_Voting02_california 와 같은 VotingRegressor 를 diabetes (442 행 · 10 컬럼, 당뇨 진행 정도) 에 적용
#   -> 02 와 코드는 같고 데이터만 load_diabetes 로 바꿨다

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import VotingRegressor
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

#2. 모델 구성
xgb = XGBRegressor()
lg = LGBMRegressor()
rf = RandomForestRegressor()
cat = CatBoostRegressor()

model = VotingRegressor(
    estimators=[("XGB", xgb), ("RF", rf), ("CAT", cat), ("LG", lg)],
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print("최종 점수 :", result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print("r2 :", r2)

##### VotingRegressor (XGB · RF · CAT · LG 평균) #####
# 최종 점수 : 0.49633252515741955
# r2 : 0.49633252515741955
# -> m15_Bagging02_diabetes 의 Bagging(RandomForest) 0.5278 · Bagging(DT) 0.5041 보다 조금 낮다
#    데이터가 442 행으로 적어서 부스팅 모델(XGB · LGBM · CatBoost) 이 과적합되기 쉽다