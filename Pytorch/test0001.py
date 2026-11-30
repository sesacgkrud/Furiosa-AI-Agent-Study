# test0001.py
#
# [목적] PyTorch 실습 환경 확인용 파일
#   - VS Code 에서 conda 가상환경(torch215) 으로 파이썬이 실행되는지 확인 (print)
#   - 그 환경에 torch 가 설치되어 import 되는지, 버전이 무엇인지 확인 (torch.__version__)

print("Hello World!")

import torch
print(torch.__version__)    # 2.15.0+cu132 -> torch 2.15.0, CUDA 13.2 용으로 빌드된 버전 (+cu132)
