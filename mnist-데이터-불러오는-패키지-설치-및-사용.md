패키지 설치방법 
```R
install.packages("dslabs")
library(dslabs)
```

mnist data 불러오기 
아래의 코드로 데이터를 불러옵니다.

```R
mnist <- read_mnist()
str(mnist)
```

불러온 데이터를 str로 살펴보면, 리스트로 된 객체임을 알 수 있고, 크게 두개의 리스트로 트레이닝 셋과 테스트 셋이 있고 그 안에 각각 개별적으로 이미지와 숫자 라벨들에 대한 행렬이 들어가 있다.  

```R
x_train <- mnist$train$images
t_train <- mnist$train$labels
x_test <- mnist$test$images
t_test <- mnist$test$labels
```
위와 같이 리스트의 원소들을 각각 트레이닝 셋의 데이터와 라벨로 분류할 수 있다. 

```R 
i <- 5
image(1:28, 1:28, matrix(x_test[5,], nrow=28)[ , 28:1], 
    col = gray(seq(0, 1, 0.05)), xlab = "", ylab="")
t_test[5]
```
이 패키지의 image 함수를 사용하면 숫자 데이터를 plot으로 나타낼 수도 있다.