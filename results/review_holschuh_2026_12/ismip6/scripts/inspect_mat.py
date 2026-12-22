import sys
from scipy.io import whosmat
for f in sys.argv[1:]:
    print('=====', f)
    for name, shape, cls in whosmat(f):
        print(f'  {name:45s} {str(shape):15s} {cls}')
