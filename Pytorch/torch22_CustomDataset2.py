# torch22_CustomDataset1.py 베이스

# [목적] Custom Dataset 대신 x · y 를 처음부터 Tensor 로 만들고 TensorDataset 으로 합쳐서 결과 비교하기
#
# [torch22_CustomDataset1.py 에서 바뀐 부분]
#   1. MyDataset class · dataset = MyDataset() 은 주석 처리
#   2. x = torch.tensor(...) (float32), y = torch.tensor(...) (int64) 로 만들고 TensorDataset(x, y) 로 합친다
#   TensorDataset 은 Tensor 를 index 로 잘라서 돌려주는 Dataset 이라 batch x 가 (batch, 1) float32 tensor 로 바로 묶인다
#   (torch22_1 은 list 안의 float64 tensor)

from torch.utils.data import Dataset, DataLoader, TensorDataset
import torch

#1. Custom Dataset 만들기
# class MyDataset(Dataset):
#     def __init__(self):
#         self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
#         self.y = [0, 1, 0, 1, 0]

#     def __len__(self):
#         return len(self.x)

#     def __getitem__(self, idx):
#         return self.x[idx], self.y[idx]

x = torch.tensor([[1.0], [2.0], [3.0], [4.0], [5.0]])  # (5, 1) float32
y = torch.tensor([0, 1, 0, 1, 0])               # (5,) int64

#2. 인스턴스 생성
# dataset = MyDataset()
dataset = TensorDataset(x, y)                   # Dataset 을 직접 만들지 않고 TensorDataset 사용 (torch15 ~ 21 방식)


#3. DataLoader에 넣음
loader = DataLoader(dataset, batch_size=2, shuffle=True)


#4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("========== 배치 :", batch_idx, "==========")
    print("x :", xb)
    print("y :", yb)

    # ========== 배치 : 0 ==========
    # x : tensor([[4.],
    #         [3.]])
    # y : tensor([1, 0])
    # ========== 배치 : 1 ==========
    # x : tensor([[1.],
    #         [2.]])
    # y : tensor([0, 1])
    # ========== 배치 : 2 ==========
    # x : tensor([[5.]])
    # y : tensor([0])

# 처음 출력 주석은 torch22_1 결과 (list 안의 float64) 를 그대로 적어 둔 것이라 실행 결과로 고쳤다
