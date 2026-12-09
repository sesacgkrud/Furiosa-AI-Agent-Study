# p05_class_init01.py 베이스

# [목적]
# 부모 클래스 변수(babo) 와 자식 클래스 변수(cheonje) 를 자식 클래스 안 · 밖에서 꺼내 쓰기
#   Son 의 __init__ 에서 babo + cheonje = 9 가 나오도록 만들어 보기
#   - super().babo : 부모(Father) 의 클래스 변수를 꺼낸다
#   - self.babo    : Son 에 babo 가 없으면 부모 Father 에서 찾아 꺼낸다 (상속) -> 주석 처리한 줄도 같은 결과 9
#   - 클래스 변수는 객체(bbb.cheonje) 로도, 클래스 이름(Son.cheonje) 으로도 꺼낼 수 있다
#   - 자식은 부모 변수를 쓸 수 있지만(bbb.babo, Son.babo), 부모는 자식 변수를 모른다 (aaa.cheonje 는 AttributeError)

# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨.")
        print(self.name, "아빠")

    babo = 4

aaa = Father("창훈")
# Father __init__ 실행됨.
# 창훈 아빠

print("==========")

class Son(Father):
    def __init__(self, name):
        print("Son __init__ 실행됨.")
        super().__init__(name)
        # babo 는 Father 의 클래스 변수 (super() 로 부모에서 꺼냄), cheonje 는 Son 의 클래스 변수 (4 + 5 = 9)
        print("babo + cheonje =", super().babo + self.cheonje)
        # print("babo + cheonje =", self.babo + self.cheonje)
        print("Son __init__ 종료.")

    cheonje = 5

bbb = Son("재민")
# Son __init__ 실행됨.
# Father __init__ 실행됨.
# 재민 아빠
# babo + cheonje = 9
# Son __init__ 종료.

print(bbb.cheonje) # 5
print(Son.cheonje) # 5
print(aaa.babo)    # 4
print(Father.babo) # 4
print(bbb.babo)    # 4
print(Son.babo)    # 4
# -> Son 에는 babo 가 없지만 부모 Father 에서 찾아온다 (상속)