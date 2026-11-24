# m15_Bagging02_diabetes.py 베이스

# [목적]
# m15_Bagging01 · 02 와 같은 Bagging 실험을 분류 데이터 breast_cancer (569 행 · 30 컬럼, 0 / 1 이진 분류) 에 적용
#   분류라서 Regressor -> Classifier 로 바꾼다
#     DecisionTreeRegressor -> DecisionTreeClassifier / RandomForestRegressor -> RandomForestClassifier
#     BaggingRegressor      -> BaggingClassifier (여러 모델의 예측을 평균이 아니라 투표 · 확률 평균으로 합친다)
#   점수 : model.score 가 r2 가 아니라 accuracy -> accuracy_score 로 확인
#   train_test_split 에 stratify=y : 0 / 1 비율을 train · test 에 똑같이 나눈다 (분류라서 사용)

import numpy as np
from sklearn.datasets import load_breast_cancer
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score
from sklearn.tree import DecisionTreeClassifier
from sklearn.ensemble import RandomForestClassifier, BaggingClassifier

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
# model = DecisionTreeClassifier()
model = BaggingClassifier(
    # DecisionTreeClassifier(),
    RandomForestClassifier(),
    n_estimators=10,
    random_state=333,
    n_jobs=-1,
    max_samples=0.8,
    # bootstrap=True,
    bootstrap=False,
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print("최종 점수 :", result)

y_pred = model.predict(x_test)
acc = accuracy_score(y_test, y_pred)
print("acc :", acc)

########### DecisionTreeClassifier ###########
# 최종 점수 : 0.9385964912280702
# acc : 0.9385964912280702

##### BaggingClassifier(DecisionTreeClassifier, bootstrap=True) #####
# 최종 점수 : 0.9122807017543859
# acc : 0.9122807017543859

##### BaggingClassifier(DecisionTreeClassifier, bootstrap=False) #####
# 최종 점수 : 0.956140350877193
# acc : 0.956140350877193
# -> 가장 높다

##### BaggingClassifier(RandomForestClassifier, bootstrap=False) #####
# 최종 점수 : 0.9385964912280702
# acc : 0.9385964912280702
# -> bootstrap=True 는 0.9298

# 회귀(california · diabetes) 처럼 Bagging 이 단독 트리보다 확실히 좋다고 보기는 어렵다

# ===== 비교 (r2 : california · diabetes / acc : cancer) =====
# | 모델                              | california | diabetes | cancer |
# | DecisionTree                      | 0.5988     | 0.0912   | 0.9386 |
# | Bagging(DT) bootstrap=True        | 0.7730     | 0.5041   | 0.9123 |
# | Bagging(DT) bootstrap=False       | 0.7780     | 0.3949   | 0.9561 |
# | Bagging(RF) bootstrap=False       | 0.8003     | 0.5278   | 0.9386 |