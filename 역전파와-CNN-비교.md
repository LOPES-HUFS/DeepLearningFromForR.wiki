# 데이터 학습하기

## CNN 모델 소개

이제 모델에 손글씨 데이터를 학습시켜 봅시다. 이번에는 CNN(Convolution Neural Network) 모델을 이용하여 학습 해보겠습니다. CNN 모델은 이미지 인식이나 음성 인식 등 다양한 분야에서 사용됩니다. 기존의 모델의 경우 데이터를 2차원으로 변형하여 형상을 무시했지만, CNN 모델은 데이터가 지닌 3차원 형상을 유지하기 때문에 데이터에 담겨 있는 공간적 정보를 인식할 수 있습니다.

```{R}

library(dslabs)
source("./layers.R")
source("./utils.R")
source("./optimizer.R")
source("./cnn_simplenet_models.R")

init <- function(tensor=FALSE){
  mnist_data <- get_data(tensor)
  #손글씨 데이터
  x_train_normalize <<- mnist_data$x_train 
  x_test_normalize <<- mnist_data$x_test
  #정답 레이블
  t_train_onehotlabel <<- making_one_hot_label(mnist_data$t_train,60000, 10)
  t_test_onehotlabel <<- making_one_hot_label(mnist_data$t_test,10000, 10)
}

```

먼저 CNN 모델 구현 및 작동에 필요한 함수를 불러옵니다. 이어서 모델이 학습 할 MNIST 데이터 셋을 가져옵니다. 다음은 이제 모델 훈련 함수를 작성할 차례입니다.

```{R}
model.train <- function(train_x,train_t, test_x, test_t, batch_size, epoch, optimizer_name){
  train_loss_list <- data.frame(loss_value = 0)
  test_acc <- data.frame(acc = 0)
  train_size <- dim(train_x)[4]
  iter_per_epoch <- max(train_size / batch_size)
  iters_num <- iter_per_epoch*epoch
  params <- list(input_dim=c(28,28,1),filter_size=5,filter_num=30,
                 pad=0,stride=1,hidden_size=100,output_size=10,
                 weight_init_std=0.01)
  network <- simple_net_params(params = params)  
  for(i in 1:iters_num){
    batch_mask <- sample(train_size ,batch_size)
    x_batch <- train_x[,,,batch_mask]
    x_batch <- array(x_batch,c(28,28,1,100))
    t_batch <- train_t[batch_mask,]
    gradient <- model.backward(model.forward,network, x_batch, t_batch)
    network <- get_optimizer(network, gradient, optimizer_name)
    loss_value <- loss(model.forward=model.forward, network = network, x_batch, t_batch)$loss
    print(loss_value)
    train_loss_list <- rbind(train_loss_list,loss_value)
    if(i %% iter_per_epoch == 0){
      acc <- model.evaluate(model.forward, network, x_test_normalize, t_test_onehotlabel)
      test_acc <- rbind(test_acc,acc)
      }
  }
  return(list(network=network,train_loss_list=train_loss_list,test_acc=test_acc))
}
```

모델 훈련 함수의 작성이 끝났으니 이제 직접 학습을 진행할 차례입니다. 학습을 위한 파라미터를 작성하고 이어서 바로 학습을 진행해 줍니다.

```{R}
init(tensor=TRUE)
pool_params <- list(pool_h=2, pool_w=2, stride=2, pad=0)

model_temp <- model.train(train_x = x_train_normalize,train_t = t_train_onehotlabel,batch_size = 100,epoch = 1,optimizer_name = "adam",TRUE)

```

모델 학습 과정은 1에폭 당 약 20분 정도가 소요됩니다. 또한, 학습이 진행되는 동안 손실함수의 값이 변동되는 것을 출력으로 볼 수 있습니다. 여기서 20에폭을 실행하기에는 너무 오랜 시간이 걸리므로 미리 학습이 진행된 가중치 파라미터를 가져옵니다.

```{R}
str(model_temp)
```

가져온 가중치와 파라미터를 이용해 모델의 성능을 테스트 해봅시다.

```{R}
model.evaluate(model.forward, network, x_test_normalize, t_test_onehotlabel)
```

## 기존 역전파 모델과 CNN 모델 비교

1에폭으로는 CNN 모델의 성능을 제대로 확인할 수 없습니다. 그렇기 때문에 약 20에폭 정도를 돌린 결과를 통해 비교해 보도록 하겠습니다. CNN 모델의 경우 역전파 모델 보다 시간이 오래 걸리기 때문에 미리 준비한 자료를 읽어와 각 모델의 성능을 비교해 보겠습니다.

먼저 Data 폴더에 있는 역전파 모델과 CNN 심플넷 모델을 20에폭 훈련시킨 가중치와 loss 값 및 테스트 셋 평가 값을 읽어옵니다. 데이터는 h5 파일로 되어 있습니다.

```{R}
library(rhdf5)

backward_20_epoch <- H5Fopen("./data/backward_20_epoch.h5")

cnn_simplenet_20 <- H5Fopen("./data/simplenet_20_epoch.h5")

```

이제 각 모델의 손실함수의 값을 비교해 보겠습니다.

```{R}

summary(backward_20$loss_list)
summary(cnn_simplenet_20$loss_list)
cnn_simplenet_20$loss_list[12001] > backward_20$loss_list[12001]
```

손실함수의 4분위수를 비교해보면 CNN 모델의 경우가 압도적으로 좋다는 것을 확인할 수 있습니다. 실제로 0이 아닌 손실함수의 최소값을 비교해보면 CNN 모델의 손실 함수 최소값이 역전파 모델의 손실함수 최소값보다 작기에 FALSE 값이 나오는 것을 확인할 수 있습니다. 0이 아닌 값을 제외하는 이유는 0은 손실함수 저장할 때 만든 데이터의 초기값으로 양쪽 모두 포함되어 있기 때문입니다.

이제 각 모델의 테스트 셋에 대한 정확도를 비교해 봅시다. 마찬가지로 요약 정보를 통해 비교해 볼 수 있습니다.

```{R}

summary(backward_20$test_acc)
summary(cnn_simplenet_20$acc_list)

max(cnn_simplenet_20$acc_list) > max(backward_20$test_acc)
```

요약 정보를 통해 보았을 때 역전파 모델의 경우 테스트 셋의 20에폭 중 평균 정확도는 91% 이지만 CNN 모델의 경우 93%로 2% 더 높은 것을 알 수 있습니다. 또한, 1,3 분위수나 중앙값 모두 CNN 모델은 98% 대이지만 역전파 모델의 경우 95~97% 사이에 있음을 알 수 있습니다. 마지막으로 양 쪽 모델의 테스트 셋 정확도의 최대값을 비교해보면, CNN 모델은 98.46%이고, 역전파 모델의 경우 97.35%로 CNN 모델의 테스트 셋 정확도가 더 높기에 TRUE 값이 나오는 것을 확인할 수 있습니다.
