# torch01_gpu.py
#
# [목적] PyTorch 가 GPU(CUDA) 를 인식하는지, 어떤 GPU · CUDA · cuDNN 버전으로 돌아가는지 확인
#   (keras1/keras35_gpu_test00.py 에서 tf.config.list_physical_devices('GPU') 로 확인한 것의 PyTorch 버전)
#
#   torch.cuda.is_available()              : CUDA 로 GPU 를 쓸 수 있으면 True, 아니면 False (CPU 로만 실행)
#   torch.cuda.device_count()              : 사용 가능한 GPU 개수
#   torch.cuda.current_device()            : 지금 사용 중인 GPU 번호 (0 부터 시작)
#   torch.cuda.get_device_name(번호)       : GPU 이름
#   torch.cuda.get_device_properties(번호) : GPU 정보, .total_memory 는 바이트 단위 -> / 1024**3 하면 GB
#   torch.version.cuda                     : torch 가 빌드된 CUDA 버전
#   torch.backends.cudnn.version()         : cuDNN 버전 (딥러닝 연산 가속 라이브러리), 없으면 None

import torch
print("torch 버전 :", torch.__version__)

cuda_available = torch.cuda.is_available()
print("CUDA 사용 가능 여부 :", cuda_available)

gpu_count = torch.cuda.device_count()
print("사용 가능 GPU 갯수 :", gpu_count)

if cuda_available:
    device = torch.cuda.current_device()
    print("현재 사용 중인 GPU 장치 ID :", device)
    print("현재 GPU 이름 :", torch.cuda.get_device_name(device))
    print("GPU 메모리 :", torch.cuda.get_device_properties(0).total_memory / 1024**3, "GB")
    # get_device_properties(0) 의 0 대신 위에서 구한 device 를 넣어도 된다 -> get_device_properties(device)
else:
    print("GPU 없음")

print("CUDA 버전 :", torch.version.cuda)
cudnn_version = torch.backends.cudnn.version()
if cudnn_version is not None:
    print("cuDNN 버전 :", cudnn_version)
else:
    print("cuDNN 없음")

# torch 버전 : 2.15.0+cu132
# CUDA 사용 가능 여부 : True
# 사용 가능 GPU 갯수 : 1
# 현재 사용 중인 GPU 장치 ID : 0
# 현재 GPU 이름 : NVIDIA GeForce RTX 4060 Laptop GPU
# GPU 메모리 : 7.99560546875 GB
# CUDA 버전 : 13.2
# cuDNN 버전 : 92600        -> 9.26.0 (주 버전 * 10000 + 부 버전 * 100 + 패치)
