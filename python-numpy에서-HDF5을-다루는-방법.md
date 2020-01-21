## 저장하기

```python
import h5py
hf = h5py.File('twoLayerNet.h5', 'w')
hf.create_dataset('W1',data=net.params['W1'], dtype=np.dtype('float64'))
hf.create_dataset('W2',data=net.params['W2'], dtype=np.dtype('float64'))
hf.create_dataset('b1',data=net.params['b1'], dtype=np.dtype('float64'))
hf.create_dataset('b2',data=net.params['b2'], dtype=np.dtype('float64'))
hf.close()
```

## 불러오기

```python
hf = h5py.File('twoLayerNet.h5', 'r')
W1 = hf.get('W1')
W1
# 아직 파이썬에 입력되지 않은 상태
# 아래 코드로 입력
W1 = np.array(new_W1)
W1.shape
hf.close()
```