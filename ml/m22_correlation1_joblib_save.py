# [목적]
# 상관계수(correlation) 1 : iris 데이터를 DataFrame 으로 만들어 joblib · pickle 로 저장
#   모델이 아니라 "데이터" 도 joblib · pickle 로 저장할 수 있다는 것을 확인한다
#   -> x(4 개 컬럼) 에 target 컬럼을 붙인 DataFrame 을 저장하고
#      m22_correlation2_joblib_load.py 에서 불러와 컬럼끼리의 상관계수(df.corr()) 를 히트맵으로 본다
#
# [코드 설명]
#   - datasets.feature_names : iris 컬럼 이름 4 개 -> DataFrame 의 columns 로 쓴다
#   - df['target'] = y : 정답(y) 도 컬럼으로 붙여야 x 컬럼과 y 의 상관관계까지 한 표로 볼 수 있다
#   - joblib.dump(df, 경로) / pickle.dump(df, open(경로, "wb")) : 모델 저장(m19 · m20) 과 같은 방법으로 df 를 저장

import numpy as np
import pandas as pd
from sklearn.datasets import load_iris
from xgboost import XGBClassifier
import joblib
import pickle

# 1. 데이터
datasets = load_iris()
print(datasets.feature_names)
# ['sepal length (cm)', 'sepal width (cm)', 'petal length (cm)', 'petal width (cm)']

x = datasets['data']
y = datasets.target

df = pd.DataFrame(x, columns=datasets.feature_names)
df['target'] = y
print(df)
#      sepal length (cm)  sepal width (cm)  petal length (cm)  petal width (cm)  target
# 0                  5.1               3.5                1.4               0.2       0
# 1                  4.9               3.0                1.4               0.2       0
# ..                 ...               ...                ...               ...     ...
# 149                5.9               3.0                5.1               1.8       2
# [150 rows x 5 columns]


# joblib, pickle로 데이터 저장해보기
path = "./_save/joblib/"
joblib.dump(df, path + "m22_상관계수1.joblib")
path = "./_save/pickle/"
pickle.dump(df, open(path + "m22_상관계수1.pickle", "wb"))
# (크로스체크에서 추가) with 문으로 저장하면 파일이 자동으로 닫힌다
# with open(path + "m22_상관계수1.pickle", "wb") as f:
#     pickle.dump(df, f)
print("저장완료!!!")
