# m17_Stacking_nalcoding01_cancer.py 베이스

# [목적]
# m17 에서 for 문으로 직접 만든 Stacking 을 sklearn StackingClassifier 로 한 번에
#   estimators      : 1단계 모델 4 개 (XGB · LGBM · CatBoost · RF)
#   final_estimator : 1단계 예측값으로 다시 훈련하는 2단계 모델 (m17 의 model2 = CatBoostClassifier)
#   cv=5            : train 을 5 조각으로 나눠, 각 1단계 모델이 훈련에 쓰지 않은 조각을 예측한 값으로 새 컬럼을 만든다
#                     -> m17 처럼 이미 본 x_train 을 예측한 값(너무 잘 맞는 값) 을 쓰지 않는다
#   n_jobs=-1       : 1단계 모델들을 병렬로 훈련

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier, StackingClassifier
from xgboost import XGBClassifier
from lightgbm import LGBMClassifier
from catboost import CatBoostClassifier

#1. 데이터
x, y = load_breast_cancer(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=444,
    stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2-1. 모델 구성
xgb = XGBClassifier()
lg = LGBMClassifier(verbose=-1)
cat = CatBoostClassifier(verbose=0)
rf = RandomForestClassifier()

model = StackingClassifier(
    estimators=[("XGB", xgb), ("LG", lg), ("CAT", cat), ("rf", rf)],
    final_estimator=CatBoostClassifier(verbose=0),
    n_jobs=-1,
    cv=5,
)

#3-2. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
y_pred = model.predict(x_test)
score_new = accuracy_score(y_test, y_pred)
print("Stacking Result :", score_new)
# Stacking Result : 0.956140350877193