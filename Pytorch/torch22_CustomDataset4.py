# torch22_CustomDataset3.py 베이스

# [목적] Tensor 변환은 __init__ 에서 한 번에 해 두고 __getitem__ 은 index 로 꺼내기만 하기, dataset[i] · len(dataset) 확인
#
# [torch22_CustomDataset3.py 에서 바뀐 부분]
#   1. __init__ 에서 x 는 float32 Tensor (5, 1), y 는 문제에 맞게 변환
#      이진분류 : float32 + reshape(-1, 1) -> (5, 1) (BCELoss 는 예측 (N, 1) 과 같은 모양 · 실수 정답)
#      다중분류 : long (CrossEntropyLoss 정답은 정수 class index) -> 주석으로 남김
#   2. __getitem__ 은 self.x[index], self.y[index] 만 돌려준다 (torch22_3 의 샘플마다 변환은 주석)
#      -> y batch 도 (batch, 1) 로 묶인다
#   3. dataset[2] 와 dataset.__getitem__(2), len(dataset) 와 dataset.__len__() 이 같은 값인지 확인

from torch.utils.data import Dataset, DataLoader
import torch

x = [[1.0], [2.0], [3.0], [4.0], [5.0]]
y = [0, 1, 0, 1, 0]

#1. Custom Dataset 만들기
class MyDataset(Dataset):
    def __init__(self, x, y):
        self.x = torch.tensor(x, dtype=torch.float32)
        # self.y = torch.tensor(y, dtype=torch.long)                    # 다중분류
        self.y = torch.tensor(y, dtype=torch.float32).reshape(-1, 1)    # 이진분류

    def __len__(self):
        return len(self.x)                      # 전체 data 갯수 반환

    def __getitem__(self, index):
        return self.x[index], self.y[index]     # 개별 샘플 반환
        # return torch.tensor(self.x[index]), torch.tensor(self.y[index])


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
    # x : tensor([[5.],
    #         [4.]])
    # y : tensor([[0.],
    #         [1.]])
    # ========== 배치 : 1 ==========
    # x : tensor([[2.],
    #         [3.]])
    # y : tensor([[1.],
    #         [0.]])
    # ========== 배치 : 2 ==========
    # x : tensor([[1.]])
    # y : tensor([[0.]])

print("==============================")
print(dataset[2])                               # (tensor([3.]), tensor([0.])) -> dataset[2] 가 __getitem__(2) 를 부른다
print(dataset.__getitem__(2))                   # (tensor([3.]), tensor([0.]))
print(len(dataset))                             # 5 -> len() 이 __len__() 을 부른다
print(dataset.__len__())                        # 5