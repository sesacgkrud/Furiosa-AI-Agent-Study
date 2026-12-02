# [목적] with torch.no_grad() 가 무엇을 끄는지 직접 확인하기 (torch04_1 evaluate 함수에서 쓴 no_grad)
#   requires_grad=True 인 w, b 로 같은 식 y = x * w + b 를 두 번 계산해서 출력을 비교한다
#   - no_grad 밖 (y1) : 계산 기록이 남아 grad_fn=<AddBackward0> 가 붙는다 -> y1.backward() 로 기울기를 구할 수 있다
#   - no_grad 안 (y2) : 계산 기록을 남기지 않아 grad_fn 이 없다 -> 값(7.) 만 나오고 backward 할 수 없다
#   - 값은 둘 다 2 * 3 + 1 = 7 로 같다. no_grad 는 결과값이 아니라 기울기 계산 기록만 끈다
#   - 평가 · 예측은 backward 를 하지 않으니 no_grad 안에서 하면 메모리를 아끼고 빠르다
#   - with 블록이 끝나면 기록이 자동으로 다시 켜진다

import torch

x = torch.tensor(2.0)                       # 입력 (기울기 필요 없음)
w = torch.tensor(3.0, requires_grad=True)   # requires_grad=True : 이 값으로 한 계산을 기록해 기울기를 구할 수 있게 한다
b = torch.tensor(1.0, requires_grad=True)

y1 = x * w + b
print(y1)   # tensor(7., grad_fn=<AddBackward0>)  <- 마지막 연산이 덧셈(+) 이라 AddBackward0

with torch.no_grad():
    y2 = x * w + b
print(y2)   # tensor(7.)  <- grad_fn 없음 (no_grad 안에서 만든 결과라 블록 밖에서 출력해도 그대로)
