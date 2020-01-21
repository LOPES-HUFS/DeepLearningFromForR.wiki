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