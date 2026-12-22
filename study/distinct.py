"""Four distinct shared-clock drafts. Test direct and low-rank computations."""
from pathlib import Path
import sys, time, csv
import numpy as np
from voice import scores
from numeric import distinct4

def main(src,out):
    base=time.perf_counter()
    with (out/'speech-distinct.csv').open('w',newline='') as f:
        w=csv.writer(f)
        w.writerow(['row','distinct','max_abs_direct','min_rate','max_rate'])
        measures=[];direct_error=0
        for j,(p,q) in enumerate(scores(src)):
            rate=distinct4(p,q)
            assert np.isfinite(rate).all() and np.min(rate)>-1e-12 and np.max(rate)<1+1e-10
            means=(p*rate).sum()
            # Four independently chosen cutoff positions. The fourth
            # deliberately stresses cases with comparable density ratios.
            idx=np.flatnonzero(q>0)
            ranks=idx[np.argsort(p[idx]/q[idx])]
            test=[int(p.argmax()),ranks[len(ranks)//2],ranks[-1],ranks[np.abs(rate[ranks]-.5).argmin()]]
            diff=max(abs(distinct4(p,q,step=.124,token=int(i))-rate[i]) for i in test)
            direct_error=max(diff,direct_error)
            assert diff<1e-10,(j,diff)
            w.writerow([j,means,diff,rate.min(),rate.max()])
            measures.append(means)
            if j%10==0:
                f.flush()
                print(j,means,direct_error,round(time.perf_counter()-base,1),flush=True)
    print('mean',np.mean(measures),'max direct error',direct_error,flush=True)
if __name__=='__main__':main(*map(Path,sys.argv[1:]))
