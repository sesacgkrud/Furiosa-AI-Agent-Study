# torch02_device.py
#
# [목적] tensor 가 어느 장치(CPU / GPU) 에 있는지 확인하고, .cuda() 로 GPU 로 옮겨 연산하기
#   - torch.tensor 로 만든 tensor 는 기본으로 CPU 메모리에 만들어진다 -> .device 가 cpu
#   - .cuda() 를 붙이면 GPU 메모리로 복사된 tensor 가 만들어진다      -> .device 가 cuda:0 (0 = 0 번째 GPU)
#   - GPU 에 있는 tensor 끼리 연산한 결과(c) 도 GPU 에 만들어진다
#   - 연산하는 tensor 들은 같은 장치에 있어야 한다 (CPU tensor + GPU tensor 는 에러)

import torch

# .cuda() 붙이기 전 : CPU 에서 연산
a = torch.tensor([1., 2., 3.])
b = torch.tensor([4., 5., 6.])

c = a + b

print(a)            # tensor([1., 2., 3.])
print(b)            # tensor([4., 5., 6.])
print(c)            # tensor([5., 7., 9.])
print(c.device)     # cpu

# .cuda() 붙인 후 : GPU 에서 연산
a = torch.tensor([1., 2., 3.]).cuda()
b = torch.tensor([4., 5., 6.]).cuda()

c = a + b

print(a)            # tensor([1., 2., 3.], device='cuda:0')
print(b)            # tensor([4., 5., 6.], device='cuda:0')
print(c)            # tensor([5., 7., 9.], device='cuda:0')
print(c.device)     # cuda:0
