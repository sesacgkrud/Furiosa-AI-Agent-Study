# torch22_CustomDataset1.py

# [목적] torch.utils.data.Dataset 을 상속해서 나만의 Dataset (Custom Dataset) 을 만들고 DataLoader 로 batch 나누기
#   지금까지는 TensorDataset(x, y) 로 합쳤는데, Dataset 을 직접 만들면 data 를 어떻게 꺼낼지 (전처리 · 모양 변환) 를 마음대로 정할 수 있다
#
# [Custom Dataset 에 꼭 만들어야 하는 method 3 개]
#   __init__    : data 준비 (여기서는 x 5 개, y 5 개 python list)
#   __len__     : 전체 data 갯수 -> DataLoader 가 batch 갯수 · index 범위를 정할 때 쓴다
#   __getitem__ : index 번째 샘플 (x, y) 하나를 돌려준다 -> DataLoader 가 batch_size 만큼 꺼내서 하나로 묶는다
#
# [결과]
#   x 를 python list 로 돌려주니 DataLoader 가 묶을 때 [tensor([2., 1.], dtype=torch.float64)] 처럼 list 안의 float64 tensor 로 나왔다
#   ([1.0] 처럼 list 안에 값이 들어 있어서 list 모양이 남고, python 실수는 float64 로 바뀐다)
#   -> torch22_2 ~ 4 에서 Tensor 로 돌려주는 방법을 비교한다

from torch.utils.data import Dataset, DataLoader

#1. Custom Dataset 만들기
class MyDataset(Dataset):
    def __init__(self):
        self.x = [[1.0], [2.0], [3.0], [4.0], [5.0]]  # 샘플 5 개, 각각 feature 1 개 (python list)
        self.y = [0, 1, 0, 1, 0]                # 정답 5 개 (0 · 1 이진분류)

    def __len__(self):                          # len(dataset) 이 부르는 method
        return len(self.x)

    def __getitem__(self, idx):                 # dataset[idx] 가 부르는 method
        return self.x[idx], self.y[idx]


#2. 인스턴스 생성
dataset = MyDataset()


#3. DataLoader에 넣음
loader = DataLoader(dataset, batch_size=2, shuffle=True)  # 5 개 / 2 -> batch 3 개 (2, 2, 1)


#4. 출력
for batch_idx, (xb, yb) in enumerate(loader):   # enumerate : (batch 번호, (x, y))
    print("========== 배치 :", batch_idx, "==========")
    print("x :", xb)
    print("y :", yb)

    # ========== 배치 : 0 ==========
    # x : [tensor([2., 1.], dtype=torch.float64)]
    # y : tensor([1, 0])
    # ========== 배치 : 1 ==========
    # x : [tensor([3., 5.], dtype=torch.float64)]
    # y : tensor([0, 0])
    # ========== 배치 : 2 ==========
    # x : [tensor([4.], dtype=torch.float64)]
    # y : tensor([1])

    # shuffle=True 이고 SEED 를 고정하지 않아서 실행할 때마다 batch 순서가 다르다
