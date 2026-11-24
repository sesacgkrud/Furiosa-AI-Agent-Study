# Pseudo Labeling 기법 : 모델을 돌려서 나온 결과로 결측치를 찾음
# Stacking : 모델을 돌려 나온 거로 컬럼을 구성해서 새로운 데이터 셋을 만듦
#          : 한 데이터로 여러 모델을 돌려서 돌리는 족족 컬럼을 만듦

# m16_Voting01_cancer.py 베이스

# [목적]
# Stacking 을 for 문으로 직접 구현 (nalcoding = 날코딩, 라이브러리 없이 직접 짠 코드)
#   1단계 : XGB · LGBM · CatBoost · RF 4 개 모델을 각각 훈련하고
#           x_train 예측값 -> train_list, x_test 예측값 -> test_list 에 모델별로 쌓는다
#   2단계 : 4 개 예측값을 컬럼 4 개로 세운 새 데이터 (np.array(list).T : (4, 455) -> (455, 4)) 를 만들고
#           CatBoostClassifier(model2) 로 한 번 더 훈련해서 x_test 새 데이터로 평가
#   -> Voting 은 예측을 투표로 합치고, Stacking 은 예측값을 새 입력 데이터로 삼아 모델이 합치는 법을 배운다
#   model.__class__.__name__ : 객체의 클래스 이름 (XGBClassifier 등) 을 문자열로 꺼내 출력에 쓴다

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.ensemble import RandomForestClassifier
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
lg = LGBMClassifier(verbose=-1)      # LightGBM 의 [LightGBM] [Info] · [Warning] 로그 끄기
cat = CatBoostClassifier(verbose=0)  # CatBoost 의 1000 번 반복 로그(0: learn ... ) 끄기
rf = RandomForestClassifier()

models = [xgb, lg, cat, rf]
train_list = []
test_list = []

for model in models:

    #3-1. 훈련
    model.fit(x_train, y_train)
    y_pred = model.predict(x_train)
    y_test_pred = model.predict(x_test)

    train_list.append(y_pred)
    test_list.append(y_test_pred)

    score = accuracy_score(y_test, y_test_pred)
    class_name = model.__class__.__name__
    print("{0} ACC: {1:.4f}".format(class_name, score))


##### 모델별 ACC (for 문) #####
# XGBClassifier ACC: 0.9649
# LGBMClassifier ACC: 0.9474
# CatBoostClassifier ACC: 0.9474
# RandomForestClassifier ACC: 0.9298

x_train_new = np.array(train_list).T
print(x_train_new.shape)    # (455, 4)

x_test_new = np.array(test_list).T
print(x_test_new.shape)     # (114, 4)

#2-2. 모델 구성
model2 = CatBoostClassifier(verbose=0)

#3-2. 훈련
model2.fit(x_train_new, y_train)

#4. 평가, 예측
y_pred_new = model2.predict(x_test_new)
score_new = accuracy_score(y_test, y_pred_new)
print("Stacking Result :", score_new)
# Stacking Result : 0.9385964912280702