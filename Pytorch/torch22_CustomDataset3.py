# torch22_CustomDataset1.py 베이스

# [목적] Custom Dataset 이 x · y 를 인자로 받고, __getitem__ 에서 샘플을 Tensor 로 바꿔 돌려주기
#
# [torch22_CustomDataset1.py 에서 바뀐 부분]
#   1. x · y list 를 class 밖에서 만들고 __init__(self, x, y) 로 받는다 -> 다른 data 도 같은 class 로 쓸 수 있다
#   2. __getitem__ 에서 샘플마다 torch.tensor(...) 로 바꿔서 돌려준다
#      -> batch x 가 (batch, 1) float32 tensor 로 묶인다 (torch22_1 은 list 안의 float64)
#   3. __getitem__ 인자 이름 idx -> index
#   __getitem__ 은 샘플을 꺼낼 때마다 불려서 변환도 매번 일어난다 -> torch22_4 에서 __init__ 에서 한 번에 바꾼다

from torch.utils.data import Dataset, DataLoader
import torch

x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
y = [0, 1, 0, 1, 0]

#1. Custom Dataset 만들기
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = x
        self.y = y

    def __len__(self):
        return len(self.x)

    def __getitem__(self, index):
        # return self.x[idx], self.y[idx]
        return torch.tensor(self.x[index]), torch.tensor(self.y[index])  # [1.0] -> tensor([1.]) float32, 0 -> tensor(0) int64


#2. 인스턴스 생성
dataset = MyDataset(x, y)


#3. DataLoader에 넣음
loader = DataLoader(dataset, batch_size=2, shuffle=True)


#4. 출력
for batch_idx, (xb, yb) in enumerate(loader):
    print("========== 배치 :", batch_idx, "==========")
    print("x :", xb)
    print("y :", yb)

    # ========== 배치 : 0 ==========
    # x : tensor([[4.],
    #         [1.]])
    # y : tensor([1, 0])
    # ========== 배치 : 1 ==========
    # x : tensor([[2.],
    #         [5.]])
    # y : tensor([1, 0])
    # ========== 배치 : 2 ==========
    # x : tensor([[3.]])
    # y : tensor([0])