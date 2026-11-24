# m15_Bagging01_california.py 베이스

# [목적]
# Voting 앙상블 : 서로 다른 종류의 모델 여러 개(XGBoost · RandomForest · CatBoost · LightGBM) 의 예측을 투표로 합친다
#   Bagging 은 같은 모델 여러 개, Voting 은 다른 모델 여러 개
#   breast_cancer (569 행 · 30 컬럼, 0 / 1 이진 분류) 라서 VotingClassifier, 점수는 accuracy
#
# [voting]
#   "hard" (default) : 각 모델이 고른 클래스(0 / 1) 중 많이 나온 쪽 (다수결)
#   "soft"           : 각 모델의 predict_proba 확률을 평균해서 높은 쪽 -> 얼마나 확신하는지까지 반영
#
# [새 모델]
#   LGBMClassifier (LightGBM) · CatBoostClassifier (CatBoost) : XGBoost 와 같은 부스팅 계열
#   -> 처음 쓸 때 pip install lightgbm / pip install catboost 로 설치
#   CatBoost 는 실행한 폴더에 catboost_info/ 훈련 기록 폴더를 만든다 (.gitignore)

import numpy as np
from sklearn.datasets import fetch_california_housing, load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, RandomForestClassifier
from sklearn.ensemble import VotingClassifier, VotingRegressor
from xgboost import XGBClassifier, XGBRegressor

# pip install lightgbm
# pip install catboost

from lightgbm import LGBMClassifier, LGBMRegressor
from catboost import CatBoostClassifier, CatBoostRegressor

#1. 데이터
x, y = load_breast_cancer(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=444,
    stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델 구성
xgb = XGBClassifier()
lg = LGBMClassifier()
rf = RandomForestClassifier()
cat = CatBoostClassifier()

model = VotingClassifier(
    estimators=[("XGB", xgb), ("RF", rf), ("CAT", cat), ("LG", lg)],
    voting="hard", # default
    # voting="soft",
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print("최종 점수 :", result)

y_pred = model.predict(x_test)
acc = accuracy_score(y_test, y_pred)
print("acc :", acc)

##### VotingClassifier (voting="hard") #####
# 최종 점수 : 0.956140350877193
# acc : 0.956140350877193

##### VotingClassifier (voting="soft") #####
# 최종 점수 : 0.9649122807017544
# acc : 0.9649122807017544