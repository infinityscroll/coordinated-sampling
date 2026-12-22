"""Two computations of round counts along recorded paths."""
import csv, json, sys
from pathlib import Path
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from numeric import width

SETS=(('HumanEval',164),('GSM8K',100),('MT-Bench',80))

def kernels(t,k):
    # Do not hide errors via renormalization or probability clipping.
    out=np.zeros(t.shape[:-1]+(k,k+1))
    for b in range(1,k+1):
        u=width(t,b)
        out[...,b-1,0]=1-u[...,0]
        out[...,b-1,1:b]=u[...,:-1]-u[...,1:]
        out[...,b-1,b]=u[...,-1]
    assert np.min(out)>-1e-12
    assert np.max(abs(out.sum(-1)-1))<1e-12
    return out

def costs(kern,depth):
    # Forward decision process. age d is the count of hits already accepted
    # in this round. At age depth the next token is the bonus.
    n,t,k,_=kern.shape
    v=np.zeros((n,depth+1,k))
    v[:,0,-1]=1
    calls=np.zeros(n)
    for j in range(t):
        calls+=v[:,0,:].sum(-1)
        u=v[:,:-1,:]@kern[:,j]
        reset=v[:,-1,:].sum(-1)+u[:,:,0].sum(-1)
        v[:,1:,:]=u[:,:,1:]
        v[:,0,:]=0
        v[:,0,-1]=reset
    assert np.max(abs(v.sum((1,2))-1))<2e-12
    return calls

def backwards(kern,depth):
    # Backward value for a round start at every position. The product
    # uses only positive-count entries, separately deriving stopping mass.
    n,t,k,_=kern.shape
    u=np.zeros((n,t,k));u[:,:,-1]=1.
    dist=np.zeros((n,t,depth+1))
    prev=np.ones((n,t))
    for d in range(depth):
        if d<t:
            u[:,:t-d,:]=np.einsum("ntb,ntbr->ntr",u[:,:t-d,:],kern[:,d:,:,1:])
            u[:,t-d:,:]=0.
        else:
            u[:]=0.
        prob=u.sum(-1)
        dist[:,:,d]=prev-prob
        prev=prob
    dist[:,:,depth]=prev
    vals=np.zeros((n,t+depth+1))
    for j in range(t-1,-1,-1):
        vals[:,j]=1+(dist[:,j]*vals[:,j+1:j+depth+2]).sum(-1)
    return vals[:,0]

def summary(gls,mp):
    sums=np.zeros((10000,2)); endpoints={}
    x=np.stack([gls,mp],axis=1)
    g=np.random.Generator(np.random.PCG64(22122026))
    start=0; avg=0.
    for name,n in SETS:
        z=x[start:start+n];start+=n
        b=g.integers(n,size=(10000,n))
        sums+=z[b].mean(axis=1)/len(SETS)
        m=z.mean(axis=0)
        avg+=m/len(SETS)
        endpoints[name]={'gls':m[0],'mpfr':m[1],'pct':100*(1-m[1]/m[0])}
    lo,hi=np.quantile(100*(1-sums[:,1]/sums[:,0]),[.025,.975])
    return {'gls':avg[0],'mpfr':avg[1],'difference':avg[0]-avg[1],'pct':100*(1-avg[1]/avg[0]),
            'bootstrap_pct':[lo,hi],'range':[float((gls-mp).min()),float((gls-mp).max())],
            'sets':endpoints}

def main(filename,out):
    t=np.load(filename,allow_pickle=False)
    assert t.shape==(344,128,2,36)
    report={}
    with (out/'calls.csv').open('w',newline='') as file:
        w=csv.writer(file)
        w.writerow(('K','L','dataset','prompt_in_dataset','gls','mpfr'))
        for k in (4,2,8):
            mats=[kernels(t[:,:,m,:],k) for m in range(2)]
            for d in (4,1,2):
                vals=[costs(a,d) for a in mats]
                err=max(float(abs(y-backwards(a,d)).max()) for y,a in zip(vals,mats))
                assert err<2e-10 and float(np.min(vals[0]-vals[1]))>-2e-10
                r=summary(*vals)
                r['forward_backward_max']=err
                pos=0
                for name,n in SETS:
                    for j in range(n):
                        w.writerow((k,d,name,j,*[float(v[pos+j]) for v in vals]))
                    pos+=n
                report[f'{k}x{d}']=r
                print(k,d,*(f'{r[a]:.7f}' for a in ['gls','mpfr','difference','pct']),r['bootstrap_pct'],r['range'])
    (out/'calls.json').write_text(json.dumps(report,indent=2)+'\n')

if __name__=='__main__':main(*map(Path,sys.argv[1:]))
