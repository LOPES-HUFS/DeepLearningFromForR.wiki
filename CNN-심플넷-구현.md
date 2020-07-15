
구현에 필요한 함수를 불러와 줍니다. 아래의 소스 코드들을 사용하기 위해 R 환경을 `setwd()`로 맞추어 줍니다.   

```{r}
source("./functions.R")
source("./utils.R")
source("./optimizer.R")
```

필요한 함수를 불러왔으면 학습에 사용할 데이터를 불러옵니다. 데이터를 불러오는데 필요한 라이브러리를 불러옵니다. 그리고 아래 함수를 통해 데이터를 불러옵니다. 

```{r}
init <- function(tensor){
  mnist_data <- get_data(tensor)
  #손글씨 데이터
  x_train_normalize <<- mnist_data$x_train 
  x_test_normalize <<- mnist_data$x_test
  #정답 레이블
  t_train_onehotlabel <<- making_one_hot_label(mnist_data$t_train,60000, 10)
  t_test_onehotlabel <<- making_one_hot_label(mnist_data$t_test,10000, 10)
}

init(TRUE)
```

이제 학습할 파라미터를 만들어 줍니다. 파라미터의 개수는 총 6개로 W1~W3, b1~b3 입니다. 아래의 코드를 통해 각 파라미터를 만들 수 있습니다. 

```{r}
make_parameter <- function(input_dim,filter_size,filter_num,pad,stride,hidden_size,output_size){
  return(list(input_dim=input_dim,filter_size=filter_size,filter_num=filter_num,
              pad=pad,stride=stride,hidden_size=hidden_size,output_size=output_size,
              weight_init_std=0.01))
}

simple_net_params <- function(params){
  input_size <- params[["input_dim"]][1]
  conv_output_size <- (input_size - params[["filter_size"]] + 2*params[["pad"]]) / params[["stride"]] + 1
  pool_output_size <- as.numeric(params[["filter_num"]] * (conv_output_size/2)^2)
  
  W1 <- params[["weight_init_std"]]*array(rnorm(n = params[["input_dim"]][3]*params[["filter_size"]]^2*params[["filter_num"]]),dim = c(params[["filter_size"]],params[["filter_size"]],params[["input_dim"]][3],params[["filter_num"]]))
  b1 <- matrix(rep(0,params[["filter_num"]]),nrow=1,ncol=params[["filter_num"]])
  W2 <- params[["weight_init_std"]]*matrix(rnorm(n = pool_output_size*params[["hidden_size"]]), 
                               nrow = pool_output_size, ncol = params[["hidden_size"]])
  b2 <- matrix(rep(0,params[["hidden_size"]]),nrow=1,ncol=params[["hidden_size"]])
  W3 <- params[["weight_init_std"]] * matrix(rnorm(params[["hidden_size"]]*params[["output_size"]]),
                                 nrow=params[["hidden_size"]],ncol=params[["output_size"]])
  b3 <- matrix(rep(0,params[["output_size"]]),nrow=1,ncol=params[["output_size"]])
  network <- list(W1=W1,b1=b1,W2=W2,b2=b2,W3=W3,b3=b3)
  return(network)
}

params <- make_parameter(c(28,28,1),5,30,0,1,100,10)
network <- simple_net_params(params = params)  

```

이제 CNN 모델을 구성하는데 필요한 함수들을 정의합니다. 

```{r}
padding <- function(input, num){
  input_nrow <- dim(input)[1]
  input_ncol <- dim(input)[2]
  n <- dim(input)[4]
  c <- dim(input)[3]
  temp <- array(0, dim = c((input_nrow + (2 * num)),(input_ncol + (2 * num)),c,n))
  temp_nrow <- nrow(temp)
  temp_ncol <- ncol(temp)
  temp[(1 + num):(temp_nrow - num), (1 + num):(temp_nrow - num),,] <- input
  return(temp)
}

im2col <- function(input, filter_h, filter_w, stride, pad){   
  N <- dim(input)[4]
  c <- dim(input)[3]
  input_h <- dim(input)[2]
  input_w <- dim(input)[1]
  pad_temp <- padding(input, pad)
  output_r <- ((input_h + 2 * pad - filter_h) %/% stride) + 1 #OK
  
  output_c <- ((input_w + 2 * pad - filter_w) %/% stride) + 1 #OK
  result <- array(0, dim = c(filter_h, filter_w,output_r, output_c, c, N))
  for(i in 0:(filter_h-1)){
    i_max <- i + (stride * output_r)
    for(j in 0:(filter_w-1)){
      j_max <- j + (stride * output_c)
      result[j+1,i+1,,,,] <- pad_temp[seq(j+1, j_max, stride), seq(i+1, i_max, stride),,]
    }
  }
  reshape_result <- matrix(aperm(result,c(1,2,5,3,4,6)),output_r*output_c*N,byrow = T)
  return(reshape_result)
}

col2im <- function(col, input_data, filter_h, filter_w, stride, pad){
  n <- dim(input_data)[4]
  c <- dim(input_data)[3]
  h <- dim(input_data)[2]
  w <- dim(input_data)[1]
  out_h <- ((h + 2 * pad - filter_h) %/% stride) + 1
  out_w <- ((w + 2 * pad - filter_w) %/% stride) + 1
  col <- aperm(array(t(col),c(filter_h,filter_w,c,out_h,out_w,n)),c(4,5,1,2,3,6))
  result <- array(0,c(h + 2*pad + stride - 1, w + 2*pad + stride - 1,c,n ))
  for(i in 1:filter_h){
    i_max <- (i +stride * out_h)-1
    for(j in 1:filter_w){
      j_max <- (j + stride * out_w)-1
      result[seq(i, i_max, stride),seq(j, j_max, stride),,] <- result[seq(i, i_max, stride),seq(j, j_max, stride),,]+col[,,i,j,,]
      
    }
  }
  new_result <- result[(1+pad):(h + pad), (1+pad):(w + pad),,]
  new_result <- array(new_result,c(dim(new_result)[1],dim(new_result)[2],c,n))
  return(new_result)
}

convolution.forward <- function(x,W,b,stride,pad){
  fn <- dim(W)[4]
  fc <- dim(W)[3]
  fh <- dim(W)[2]
  fw <- dim(W)[1]
  n <- dim(x)[4]
  c <- dim(x)[3]
  h <- dim(x)[2]
  w <- dim(x)[1]
  out_h <- ((h + 2 * pad - fh) %/% stride) + 1
  out_w <- ((w + 2 * pad - fw) %/% stride) + 1
  col <- im2col(x, fh, fw, stride, pad)
  col_w <- t(matrix(aperm(W,c(3,4,1,2)),fn*fc,fh*fw))
  out <- sweep(col%*%col_w,2,b,"+") 
  out <- aperm(array(out,c(out_h,out_w,n,fn)),c(1,2,4,3))
  return(list(out=out,x=x,col=col,col_w=col_w,W=W))
}

convolution.backward <- function(convolution_forward,dout,stride=1,pad=0){
  fn <- dim(convolution_forward$W)[4]
  fc <- dim(convolution_forward$W)[3]
  fh <- dim(convolution_forward$W)[2]
  fw <- dim(convolution_forward$W)[1]
  new_dout <- matrix(aperm(dout,c(1,2,4,3)),ncol=fn)
  db <- colSums(new_dout)
  dW <- t(convolution_forward$col)%*%new_dout
  dW <- array(dW,c(fw,fh,fc,fn))
  dcol <- new_dout%*%t(convolution_forward$col_w)
  dx <- col2im(dcol, convolution_forward$x, fh, fw,stride, pad)
  return(list(dx=dx,dW=dW,db=db))
}

pooling.forward <- function(x, pool_h, pool_w, stride, pad){
  n <- dim(x)[4]
  c <- dim(x)[3]
  h <- dim(x)[2]
  w <- dim(x)[1]
  out_h <- ((h + 2 * pad - pool_h) %/% stride) + 1
  out_w <- ((w + 2 * pad - pool_w) %/% stride) + 1
  col_im <- im2col(x, pool_h, pool_w, stride, pad)
  col <- matrix(t(col_im), ncol=pool_h*pool_w,byrow=T)
  arg_max <- matrix(0,nrow=NROW(col))
  out <- matrix(0,nrow=NROW(col))
  for(i in 1:NROW(col)){
    if(sum(col[i,])==0){
      arg_max[i,] <- 1
    }
    else{
      arg_max[i,] <- which.max(col[i,])
    }
    out[i,] <- max(col[i,])
  }
  out <- aperm(array(out,c(c,out_h,out_w,n)),c(2,3,1,4))
  return(list(out=out,x=x,argmax=arg_max))
  
}

pooling.backward <- function(pool_forward,dout,pool_h,pool_w,stride,pad){
  dout <- aperm(dout,c(3,1,2,4))
  pool_size <- pool_h * pool_w
  dmax <- matrix(0,nrow = length(dout), ncol = pool_size)
  dmax[cbind(1:length(dout),pool_forward$argmax)]<-c(dout)
  dmax <- array(t(dmax),dim = c(pool_size,dim(dout)))
  dcol <- matrix(dmax,dim(dmax)[3]*dim(dmax)[4]*dim(dmax)[5],dim(dmax)[1]*dim(dmax)[2],T)
  dx <- col2im(dcol,pool_forward$x,pool_h,pool_w,stride,pad)
  return(dx)
}


flatten.forward <- function(x){
  n <- dim(x)[4]
  c <- dim(x)[3]
  h <- dim(x)[2]
  w <- dim(x)[1]
  out <- matrix(0, nrow = n, ncol = h*w*c)
  mask <- dim(x)
  for(i in 1:n){
    data <- x[,,,i]
    temp <- matrix(data, nrow = 1, ncol = h*w*c)
    out[i,] <- temp
  }
  return(list(out = out , mask = mask))
  
}
flatten.backward <- function(flatten_forward,dout){
  temp_out <- array(t(dout), dim = flatten_forward$mask)
  return(aperm(temp_out, c(2, 1, 3, 4)))
}

forward <- function(name, x, params=NA){
  if(all(is.na(params)) == TRUE){
    if(name=="Flatten"){return(flatten.forward(x))}
    if(name =="ReLU"){return(Relu.forward(x))}
  }
  else{
    if(name=="Affine"){return(Affine.forward(params[["W"]],params[["b"]], x=x))}
    if(name == "SoftmaxWithLoss"){return(SoftmaxWithLoss.forward(x,params[["t"]]))}
    if(name=="Convolution"){return(convolution.forward(x=x,W=params[["W"]],b=params[["b"]],
                                                       stride = params[["stride"]],pad = params[["pad"]]))}
    if(name == "Pooling"){return(pooling.forward(x, params[["pool_h"]], params[["pool_w"]], 
                                                 params[["stride"]], params[["pad"]]))}
  }
}

backward <- function(name,forward,dout,params=NA){
  if(all(is.na(params))==FALSE){
    return(pooling.backward(forward,dout,params[["pool_h"]],params[["pool_w"]],params[["stride"]],params[["pad"]]))
  }
  if(all(is.na(params))==TRUE){
    if(name == "ReLU"){return(Relu.backward(forward,dout))}
    if(name == "Affine"){return(Affine.backward(forward,dout))}
    if(name == "SoftmaxWithLoss"){return(SoftmaxWithLoss.backward(forward,dout))}
    if(name == "Convolution"){return(convolution.backward(forward,dout))}
    if(name == "Flatten"){return(flatten.backward(forward,dout))}
  }
}
  

```

모델 학습에 필요한 함수들을 정의해 줍니다. 

```{r}
pool_params <- list(pool_h=2, pool_w=2, stride=2, pad=0)
model.forward_test <- function(network, x){
  conv_params <- list(W = network$W1,b = network$b1, stride = 1, pad = 0)
  affine_params_1 <- list(W = network$W2,b = network$b2)
  affine_params_2 <- list(W = network$W3,b = network$b3)
  
  conv_temp <- forward("Convolution",x,conv_params)
  relu_temp_1 <- forward("ReLU",conv_temp$out)
  pool_temp <- forward("Pooling",relu_temp_1$out,pool_params)
  flatten_temp <- forward("Flatten",pool_temp$out)
  affine_temp_1 <- forward("Affine",flatten_temp$out,affine_params_1)
  relu_temp_2 <- forward("ReLU",affine_temp_1$out)
  affine_temp_2 <- forward("Affine",relu_temp_2$out,affine_params_2)
  return(list(x = affine_temp_2$out, Affine_1.forward = affine_temp_1, Affine_2.forward = affine_temp_2, Relu_1.forward = relu_temp_1,Relu_2.forward = relu_temp_2,conv_temp = conv_temp,pool_temp=pool_temp,flatten = flatten_temp))
}

loss_test <- function(model.forward, network, x, t){
  softmax_params <- list(t = t)
  temp <- model.forward(network, x)
  y <- temp$x
  last_layer.forward <- forward("SoftmaxWithLoss",y,softmax_params) # 이부분 뭔가 이상 
  return(list(loss = last_layer.forward$loss, softmax = last_layer.forward, predict =  temp))
}

gradient_test <- function(model.forward, network, x, t) {
  # 순전파
  loss_temp <- loss_test(model.forward, network, x, t)
  # 역전파
  dout <- 1
  dout <- backward("SoftmaxWithLoss",loss_temp$softmax,dout)
  dout1 <- backward("Affine",loss_temp$predict$Affine_2.forward,dout$dx)
  dout2 <- backward("ReLU",loss_temp$predict$Relu_2.forward,dout1$dx)
  dout3 <- backward("Affine",loss_temp$predict$Affine_1.forward,dout2$dx)
  dout_3 <- backward("Flatten",loss_temp$predict$flatten,dout3$dx)
  dx <- backward("Pooling",loss_temp$predict$pool_temp,dout_3,pool_params)
  dx1 <- backward("ReLU",loss_temp$predict$Relu_1.forward,dx)
  dx2 <- backward("Convolution",loss_temp$predict$conv_temp,dx1$dx)
  grads  <- list(W1  =  dx2$dW, b1  =  dx2$db, W2  =  dout3$dW, b2  =  dout3$db, W3 = dout1$dW, b3 = dout1$db)
  return(grads)
}


```

학습 과정을 저장할 변수를 정의 합니다. 

```{r}
train_loss_list <- data.frame(loss_value = 0)
```

학습 과정을 함수로 구현합니다. 

```{r}
model.evaluate <- function(model, network, x, t){
  
  temp <- model(network, x)
  y <- max.col(temp$x)
  t <- max.col(t)
  accuracy <- ifelse(NROW(dim(x))==2,sum(ifelse(y == t,1,0)) / dim(x)[1], sum(ifelse(y == t,1,0)) / dim(x)[4])
  #accuracy <- (sum(ifelse(y == t,1,0))) / dim(x)[1]
  return(accuracy)
}


model.train <- function(train_x,train_t, test_x, test_t, batch_size, iters_num, optimizer_name, debug=FALSE){
  train_size <- dim(train_x)[4]
  iter_per_epoch <- max(train_size / batch_size)
  
  params <- make_parameter(c(28,28,1),5,30,0,1,100,10)
  network <- simple_net_params(params = params)  
  for(i in 1:iters_num){
    batch_mask <- sample(train_size ,batch_size)
    x_batch <- train_x[,,,batch_mask]
    x_batch <- array(x_batch,c(28,28,1,100))
    t_batch <- train_t[batch_mask,]
    
    gradient <- gradient_test(model.forward_test,network, x_batch, t_batch)
    network <- get_optimizer(network, gradient, optimizer_name)
    
    if(debug){
      if(i %% iter_per_epoch == 0){
        train_acc <- model.evaluate(model.forward_test, network, train_x, train_t)
        test_acc <- model.evaluate(model.forward_test, network, test_x, test_t)
        print(c(train_acc, test_acc))
      }
    }
  }
  
  train_accuracy <- model.evaluate(model.forward_test, network, train_x, train_t)
  test_accuracy <- model.evaluate(model.forward_test, network, test_x, test_t)
  
  return(c(train_accuracy, test_accuracy))
}
```

20에폭을 훈련시켜 성능을 평가합니다. 

```{r}
model.train(train_x = x_train_normalize,train_t = t_train_onehotlabel,x_test_normalize,t_test_onehotlabel,batch_size = 100,iters_num = 12000,optimizer_name = "adam",debug = TRUE)
```