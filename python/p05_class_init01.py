# [목적]
# 클래스 상속과 __init__ (생성자) 실행 순서 확인
#   class 자식(부모) : 부모 클래스의 메서드 · 변수를 그대로 물려받는다 (상속)
#   __init__(self, name) : 객체를 만들 때 (Father("창훈")) 자동으로 실행되는 생성자
#     self.name = name -> 만든 객체마다 따로 갖는 인스턴스 변수
#   super().__init__(name) : 자식 생성자 안에서 부모 생성자를 불러 부모 쪽 초기화(self.name 저장 · 출력) 를 실행한다
#     -> Son("재민") 을 만들면 Son __init__ 시작 -> Father __init__ -> Son __init__ 종료 순서로 출력된다
#   babo = 4 / cheonje = 5 : 메서드 밖, 클래스 안에 쓴 클래스 변수 (모든 객체가 같이 쓰는 값, p05_class_init02 에서 꺼내 쓴다)
#
# def father(name) 처럼 함수로 만들면 이름을 받아 출력만 하고 끝나지만,
# class 로 만들면 객체 안에 name 을 저장해 두고 상속으로 Son 이 Father 의 기능을 재사용할 수 있다

# def father(name):

class Father:
    def __init__(self, name):
        self.name = name
        print("Father __init__ 실행됨.")
        print(self.name, "아빠")
        
aaa = Father("창훈")
# Father __init__ 실행됨.
# 창훈 아빠

print("==========")

class Son(Father):
    def __init__(self, name):
        print("Son __init__ 실행됨.")
        super().__init__(name)
        print("Son __init__ 종료.")

bbb = Son("재민")
# Son __init__ 실행됨.
# Father __init__ 실행됨.
# 재민 아빠
# Son __init__ 종료.