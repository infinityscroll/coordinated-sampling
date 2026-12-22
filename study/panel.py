"""Compute the entire conditional transition panel on the pinned target paths."""
from pathlib import Path
import sys,hashlib,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from numeric import tails,width
digest='5fd0112d58f61d3523ef7d60a04f49888b79a331187ec305dad9e1b64b94072f'
def compute(p, dest):
    assert hashlib.sha256(p.read_bytes()).hexdigest()==digest
    data=np.load(p,allow_pickle=False)
    x=data['weights']
    y=data['columns']
    assert x.shape==(344,128,2,101) and np.array_equal(data['indices'],np.arange(344))
    assert (np.abs(x.sum(axis=-1)-1)<1e-13).all() and not x[:,:,1,-1].any()
    assert int((y==100).sum())==68
    t0=time.perf_counter()
    t=tails(x,y)
    print('primary',round(time.perf_counter()-t0,2),t.shape,'range',t.min(),t.max(),flush=True)
    for b in range(1,9):
        v=width(t,b)
        gap=v[:,:,1]-v[:,:,0]
        print('width',b, 'min gain',gap.min(),'max',gap.max(),'decreases below -1e-12',np.count_nonzero(gap<-1e-12),flush=True)
        assert gap.min()>-1e-12 and v.min()>-1e-12 and v.max()<1+1e-12
        if b>1:
            assert np.max(np.diff(v,axis=-1))<1e-12
            assert np.min(v[:,:,1,:-1]-width(t,b-1)[:,:,1,:])>-1e-12
    np.save(dest,t,allow_pickle=False)
    other=tails(x,y,h=.096)
    print('max absolute change across grid',np.max(abs(t-other)),flush=True)
    assert np.max(abs(t-other))<1e-12
if __name__=='__main__':
    compute(*map(Path,sys.argv[1:]))
