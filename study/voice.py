"""Full-vocabulary one-step results under the two iid rules."""
from pathlib import Path
import csv,hashlib,sys,time
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from numeric import all_tokens

def scores(file):
    assert hashlib.sha256(file.read_bytes()).hexdigest()=='43fee5b16652fe8b76147ea2b336d103b15ef33a3b3a57b59be5157c44b16fbb'
    z=np.load(file,allow_pickle=False)
    u,v=[z[k].astype(float) for k in ('p_logits','q_logits')]
    assert u.shape==v.shape==(198,51864)
    assert np.array_equal(np.isfinite(u),np.isfinite(v))
    def softmax(row):
        z=np.exp(row-np.max(row));return z/np.sum(z)
    for a,b in zip(u,v):yield softmax(a),softmax(b)

def measure(p,q,k,h):
    g,m=all_tokens(p,q,k,h)
    assert np.min(m-g)>-1e-11 and np.max(m)<1+1e-11 and np.min(g)>-1e-11
    gls=np.sum(p*g);mpfr=np.sum(p*m)
    # If a fresh p is used on a miss, the unconditional law becomes
    # p_i * g_i + p_i * (1-gls), as opposed to p_i.
    d=p*(g-gls)
    tv=.5*abs(d).sum()
    assert tv<=.25+1e-12
    return [gls,mpfr,tv,d.max(),d.min()]

def voice(src,out):
    start=time.perf_counter()
    rows=[]; maxdiff=0.
    for j,(p,q) in enumerate(scores(src)):
        u=measure(p,q,4,.15)
        rows.append(u)
        z=measure(p,q,4,.096)
        maxdiff=max(maxdiff,max(abs(a-b) for a,b in zip(u,z)))
        if j%40==0:print(j,round(time.perf_counter()-start,1),flush=True)
    print('maximum grid sensitivity',maxdiff)
    assert maxdiff<1e-11
    with (out/'speech-iid.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','gls','mpfr','redraw_tv','largest_increase','largest_decrease'])
        w.writerows([[j,*row] for j,row in enumerate(rows)])
    rows=np.asarray(rows)
    print('means',rows.mean(0),'worst TV',np.argmax(rows[:,2]),np.max(rows[:,2]),
          'count above .01',sum(rows[:,2]>.01),'largest increase/decrease',np.max(rows[:,3]),np.min(rows[:,4]))
if __name__=='__main__':voice(*map(Path,sys.argv[1:]))
