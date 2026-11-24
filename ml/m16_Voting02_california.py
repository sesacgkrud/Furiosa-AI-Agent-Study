# m16_Voting01_cancer.py 베이스

# [목적]
# m16_Voting01_cancer 의 Voting 앙상블을 회귀 데이터 california (20640 행 · 8 컬럼, 집값) 에 적용
#   회귀라서 Classifier -> Regressor 로 바꾼다
#     XGBClassifier -> XGBRegressor / LGBMClassifier -> LGBMRegressor
#     RandomForestClassifier -> RandomForestRegressor / CatBoostClassifier -> CatBoostRegressor
#     VotingClassifier -> VotingRegressor : 네 모델의 예측값을 평균해서 최종 예측
#   - VotingRegressor 에는 voting="hard" / "soft" 옵션이 없다 (투표할 클래스 · 확률이 없고 숫자를 평균하므로)
#   - y 가 연속값이라 train_test_split 에 stratify=y 를 쓰면 에러 -> 뺀다
#   - 점수 : model.score 가 r2 -> r2_score 로 확인

import numpy as np
from sklearn.datasets import fetch_california_housing
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import r2_score
from sklearn.ensemble import RandomForestRegressor
from sklearn.ensemble import VotingRegressor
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
# 최종 점수 : 0.8415936295070587
# r2 : 0.8415936295070587