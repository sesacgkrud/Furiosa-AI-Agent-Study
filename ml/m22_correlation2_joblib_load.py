# m22_correlation1_joblib_save.py 베이스

# [목적]
# 상관계수(correlation) 2 : 저장한 iris DataFrame 을 불러와 상관계수 표 · 히트맵 그리기
#   df.corr() : 컬럼 두 개씩 짝지어 피어슨 상관계수를 구한 표 (-1 ~ 1)
#     1 에 가까울수록 같이 커지고(양의 상관), -1 에 가까울수록 하나가 커지면 하나는 작아진다(음의 상관), 0 이면 직선 관계가 없다
#   -> target 행(열)을 보면 어떤 컬럼이 정답과 관계가 큰지 알 수 있다
#
# [코드 설명]
#   - sns.heatmap(data=df.corr(), square=True, annot=True, cbar=True)
#     square=True : 칸을 정사각형으로 / annot=True : 칸 안에 숫자 표시 / cbar=True : 오른쪽에 색 막대(범례)
#   - seaborn 은 matplotlib 위에서 동작하는 시각화 라이브러리라 그림을 띄우는 것은 plt.show()

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from xgboost import XGBClassifier
import joblib
import pickle

# 1. 데이터
path = "./_save/joblib/"
df = joblib.load(path + "m22_상관계수1.joblib")

# (크로스체크에서 추가) pickle 로 저장한 파일을 불러와도 같은 df 가 나온다
# path = "./_save/pickle/"
# with open(path + "m22_상관계수1.pickle", "rb") as f:
#     df = pickle.load(f)

print(df)

print("========================== 상관관계 히트맵 ==========================")
print(df.corr())
#                    sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)    target
# sepal length (cm)           1.000000         -0.117570           0.871754          0.817941  0.782561
# sepal width (cm)           -0.117570          1.000000          -0.428440         -0.366126 -0.426658
# petal length (cm)           0.871754         -0.428440           1.000000          0.962865  0.949035
# petal width (cm)            0.817941         -0.366126           0.962865          1.000000  0.956547
# target                      0.782561         -0.426658           0.949035          0.956547  1.000000
# -> target 과는 petal width(0.957) · petal length(0.949) 가 가장 강한 양의 상관, sepal width 는 -0.427 음의 상관
# -> petal length 와 petal width 끼리도 0.963 으로 거의 같이 움직인다

import matplotlib.pyplot as plt
import seaborn as sns

sns.heatmap(data=df.corr(), square=True, annot=True, cbar=True)
plt.show()
