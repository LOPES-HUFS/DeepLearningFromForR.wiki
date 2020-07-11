# CNN 학습 구현 
 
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
input_dim <- c(1, 28, 28)
weight_init_std <- 0.01
filter_num <- 30
filter_size <- 5
pad <- 0 
stride <- 1
hidden_size <- 100
output_size <- 10
input_size <- input_dim[2]
conv_output_size <- (input_size - filter_size + 2*pad) / stride + 1
pool_output_size <- as.numeric(filter_num * (conv_output_size/2) * (conv_output_size/2))


W1 <- weight_init_std*array(rnorm(n = input_dim[1]*filter_size*filter_size*filter_num),dim = c(filter_size,filter_size,input_dim[1],filter_num))
b1 <- matrix(rep(0,filter_num),nrow=1,ncol=filter_num)
W2 <- weight_init_std*matrix(rnorm(n = pool_output_size*hidden_size), nrow = pool_output_size, ncol = hidden_size)
b2 <- matrix(rep(0,hidden_size),nrow=1,ncol=hidden_size)
W3 <- weight_init_std * matrix(rnorm(hidden_size*output_size),nrow=hidden_size,ncol=output_size)
b3 <- matrix(rep(0,output_size),nrow=1,ncol=output_size)
network <- list(W1=W1,b1=b1,W2=W2,b2=b2,W3=W3,b3=b3)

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
  new_result_reshape <- array(new_result,c(dim(new_result)[1],dim(new_result)[2],c,n))
  return(new_result_reshape)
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
  new_out <- aperm(array(out,c(out_h,out_w,n,fn)),c(1,2,4,3))
  return(list(out=new_out,x=x,col=col,col_w=col_w,W=W))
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
  new_out <- aperm(array(out,c(c,out_h,out_w,n)),c(2,3,1,4))
  return(list(out=new_out,x=x,argmax=arg_max,col=col))
  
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
  return(list(out = out , mask = mask, x=x))
  
}
flatten.backward <- function(flatten_forward,dout){
  n <- dim(dout)[1]
  out <- array(0,dim = flatten_forward$mask)
  for(i in 1:n){
    dx <- array(dout[i,],dim = flatten_forward$mask[1:3])
    out[,,,i] <- dx
  }
  return(out)
}

```

모델 학습에 필요한 함수들을 정의해 줍니다. 

```{r}
model.forward <- function(network, x){
  conv_temp <- convolution.forward(x,network$W1,network$b1,1,0)
  relu_temp1 <- Relu.forward(conv_temp$out)
  pool_temp <- pooling.forward(relu_temp1$out,2,2,2,0)
  flatten_temp <- flatten.forward(pool_temp$out)
  affine_temp1 <- Affine.forward(network$W2,network$b2,flatten_temp$out)
  relu_temp2 <- Relu.forward(affine_temp1$out)
  affine_temp2 <- Affine.forward(network$W3,network$b3,relu_temp2$out)
  return(list(x = affine_temp2$out, Affine_1.forward = affine_temp1, Affine_2.forward = affine_temp2, Relu_1.forward = relu_temp1,Relu_2.forward =relu_temp2,conv_temp=conv_temp,pool_temp=pool_temp,flatten = flatten_temp))
}

loss <- function(model.forward, network, x, t){
  temp <- model.forward(network, x)
  y <- temp$x
  last_layer.forward <- SoftmaxWithLoss.forward(y, t)
  return(list(loss = last_layer.forward$loss, softmax = last_layer.forward, predict =  temp))
}

gradient <- function(model.forward, network, x, t) {
  # 순전파
  loss_temp <- loss(model.forward, network, x, t)
  # 역전파
  dout <- 1
  dout <- SoftmaxWithLoss.backward(loss_temp$softmax,dout)
  dout1 <- Affine.backward(loss_temp$predict$Affine_2.forward,dout$dx)
  dout2 <- Relu.backward(loss_temp$predict$Relu_2.forward,dout1$dx)
  dout3 <- Affine.backward(loss_temp$predict$Affine_1.forward,dout2$dx)
  dout_3 <- flatten.backward(loss_temp$predict$flatten,dout3$dx)
  dx <- pooling.backward(loss_temp$predict$pool_temp,dout_3,2,2,2,0)
  dx1 <- Relu.backward(loss_temp$predict$relu_temp1,dx)
  dx2 <- convolution.backward(loss_temp$predict$conv_temp,dx1$dx)
  grads  <- list(W1  =  dx2$dW, b1  =  dx2$db, W2  =  dout3$dW, b2  =  dout3$db, W3 = dout1$dW, b3 = dout1$db)
  return(grads)
}
```

학습 과정을 저장할 변수를 정의 합니다. 

```{r}
train_loss_list <- data.frame(lossvalue = 0)
```

1에폭 정도 학습을 진행합니다. 

```{r}
for(i in 1: 600){
  batch_mask <- sample(60000 ,100)
  x_batch <- x_train_normalize[,,,batch_mask]
  x_batch <- array(x_batch,c(28,28,1,100))
  t_batch <- t_train_onehotlabel[batch_mask,]
  
  grad <- gradient(model.forward = model.forward, network = network, x_batch, t_batch)
  
  network <- adam.update(network, grad,optimizer$Adam$iter,optimizer$Adam$m,optimizer$Adam$v)
  
  if(i == 600){
    train_loss_list$loss_value <- loss(model.forward=model.forward, network = network, x_batch, t_batch)$loss
  }
}

# 어큐레이시 

model.evaluate <- function(model, network, x, t){
  
  temp <- model(network, x)
  y <- max.col(temp$x)
  t <- max.col(t)
  accuracy <- ifelse(NROW(dim(x))==2,sum(ifelse(y == t,1,0)) / dim(x)[1], sum(ifelse(y == t,1,0)) / dim(x)[4])
  #accuracy <- (sum(ifelse(y == t,1,0))) / dim(x)[1]
  return(accuracy)
}
```

성능을 평가합니다. 

```{r}
model.evaluate(model = model.forward, network, x_test_normalize,t_test_onehotlabel)
```
