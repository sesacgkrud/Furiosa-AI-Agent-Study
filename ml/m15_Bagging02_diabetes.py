# m15_Bagging01_california.py 베이스

# [목적]
# m15_Bagging01_california 와 같은 BaggingRegressor 실험을 diabetes 데이터(442 행 · 10 컬럼, 회귀)에 적용
#   DecisionTreeRegressor 단독 / BaggingRegressor(DecisionTree) bootstrap True · False / BaggingRegressor(RandomForest) 비교
#   -> 데이터가 442 행으로 적어서 트리 하나는 과적합이 심하고 (r2 0.1 안팎), Bagging 으로 여러 개를 평균하면 크게 오른다

import numpy as np
from sklearn.datasets import load_diabetes
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler
from sklearn.metrics import accuracy_score, r2_score
from sklearn.tree import DecisionTreeClassifier, DecisionTreeRegressor
from sklearn.ensemble import RandomForestRegressor, BaggingRegressor

#1. 데이터
x, y = load_diabetes(return_X_y=True)
x_train, x_test, y_train, y_test = train_test_split(
    x, y, train_size=0.8, random_state=444,
    # stratify=y,
)

scaler = MinMaxScaler()
x_train = scaler.fit_transform(x_train)
x_test = scaler.transform(x_test)

#2. 모델 구성
# model = DecisionTreeRegressor()
model = BaggingRegressor(
    # DecisionTreeRegressor(),
    RandomForestRegressor(),
    n_estimators=10,
    random_state=333,
    n_jobs=-1,
    max_samples=0.8,
    bootstrap=True,
    # bootstrap=False,
)

#3. 훈련
model.fit(x_train, y_train)

#4. 평가, 예측
result = model.score(x_test, y_test)
print("최종 점수 :", result)

y_pred = model.predict(x_test)
r2 = r2_score(y_test, y_pred)
print("r2 :", r2)

########### DecisionTreeRegressor ###########
# 최종 점수 : 0.09118444925970604
# r2 : 0.09118444925970604

##### BaggingRegressor(DecisionTreeRegressor, bootstrap=True) #####
# 최종 점수 : 0.5041016881227156
# r2 : 0.5041016881227156

##### BaggingRegressor(DecisionTreeRegressor, bootstrap=False) #####
# 최종 점수 : 0.39487249945549385
# r2 : 0.39487249945549385
# -> california 와 반대로 bootstrap=True 가 더 높다
#    중복 없이 80% 를 뽑으면 트리 10 개가 비슷한 데이터를 보게 되어, 데이터가 적을 때는 다양성이 떨어진다

##### BaggingRegressor(RandomForestRegressor, bootstrap=False) #####
# 최종 점수 : 0.5278029526396057
# r2 : 0.5278029526396057
# -> 가장 높다. RandomForest 자체가 트리 100 개 앙상블이라 bootstrap 에 따른 차이가 작다 (bootstrap=True : 0.5206)

# ===== 비교 (california / diabetes) =====
# | 모델                              | california | diabetes |
# | DecisionTreeRegressor             | 0.5988     | 0.0912   |
# | Bagging(DT) bootstrap=True        | 0.7730     | 0.5041   |
# | Bagging(DT) bootstrap=False       | 0.7780     | 0.3949   |
# | Bagging(RF) bootstrap=False       | 0.8003     | 0.5278   |
