기본적인 값들 저장

```python
input_dim=(1, 28, 28)
conv_param_1 = {'filter_num':16, 'filter_size':3, 'pad':1, 'stride':1}
conv_param_2 = {'filter_num':16, 'filter_size':3, 'pad':1, 'stride':1}
conv_param_3 = {'filter_num':32, 'filter_size':3, 'pad':1, 'stride':1}
conv_param_4 = {'filter_num':32, 'filter_size':3, 'pad':2, 'stride':1}
conv_param_5 = {'filter_num':64, 'filter_size':3, 'pad':1, 'stride':1}
conv_param_6 = {'filter_num':64, 'filter_size':3, 'pad':1, 'stride':1}
hidden_size=50
output_size=10

pre_node_nums = np.array([1*3*3, 16*3*3, 16*3*3, 32*3*3, 32*3*3, 64*3*3, 64*4*4, hidden_size])
weight_init_scales = np.sqrt(2.0 / pre_node_nums)  # ReLUを使う場合に推奨される初期値
```

값을 저장할 장소와 for 문에서 사용할 변수 만든다.

```python
params = {}
pre_channel_num = input_dim[0]
```

본격적으로 만드는 코드

```python
for idx, conv_param in enumerate([conv_param_1, conv_param_2, conv_param_3, conv_param_4, conv_param_5, conv_param_6]):
    params['W' + str(idx+1)] = weight_init_scales[idx] * np.random.randn(conv_param['filter_num'], pre_channel_num, conv_param['filter_size'], conv_param['filter_size'])
    params['b' + str(idx+1)] = np.zeros(conv_param['filter_num'])
    pre_channel_num = conv_param['filter_num']
    params['W7'] = weight_init_scales[6] * np.random.randn(64*4*4, hidden_size)
    params['b7'] = np.zeros(hidden_size)
    params['W8'] = weight_init_scales[7] * np.random.randn(hidden_size, output_size)
    params['b8'] = np.zeros(output_size)
```

만든 결과

```python
>>> params['W1'].shape, params['W2'].shape, params['W3'].shape, params['W4'].shape
((16, 1, 3, 3), (16, 16, 3, 3), (32, 16, 3, 3), (32, 32, 3, 3))
>>> params['W5'].shape, params['W6'].shape, params['W7'].shape, params['W8'].shape
((64, 32, 3, 3), (64, 64, 3, 3), (1024, 50), (50, 10))
>>> params['b1'].shape, params['b2'].shape, params['b3'].shape, params['b4'].shape
((16,), (16,), (32,), (32,))
>>> params['b5'].shape, params['b6'].shape, params['b7'].shape, params['b7'].shape
((64,), (64,), (50,), (50,))
```