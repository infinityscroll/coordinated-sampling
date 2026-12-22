"""Small-case reference for local shared randomness. Pure Python, exact rationals.

All returned tail vectors have positions 1..k (position 0 equals 1).
p is the target, q is the proposal. No numerical quadrature.
"""
from collections import defaultdict
from fractions import Fraction as F
from itertools import combinations
from math import comb


def normalize(x):
    y = list(map(F, x))
    if not y or min(y) < 0 or not sum(y):
        raise ValueError('nonnegative, nonzero weights required')
    return tuple(v / sum(y) for v in y)


def curve(p,q,i):
    """(breakpoint s, B(s), positive slope immediately to its right)."""
    if p[i] <= 0 or q[i] <= 0:
        raise ValueError('conditional target must be in both supports')
    ratios = sorted(set(a/b for a,b in zip(p,q,strict=True) if b and a*q[i] >= p[i]*b))
    return [(s,sum(max(F(0),s*b-a) for a,b in zip(p,q)),sum(b for a,b in zip(p,q) if s*b>=a)) for s in ratios]


def poly_integral(l,r,y,z,a,b):
    """Integral of u**a * (affine function of u from y to z)**b."""
    return (r-l)*sum(comb(a,u)*comb(b,v) * l**(a-u)*r**u*y**(b-v)*z**v
                     / (comb(a+b,u+v)*(a+b+1))
                     for u in range(a+1) for v in range(b+1))


def mpfr(p,q,i,k):
    p,q=normalize(p),normalize(q)
    if p[i]==0 or k<1 or len(p)!=len(q):
        raise ValueError('undefined conditional distribution')
    if not q[i]:
        return [F(1)]+[F(0)]*k
    pts=curve(p,q,i)
    d=pts[0][1]
    result=[F(1), 1-(d/(1+d))**k]+[F(0)]*(k-1)
    r=p[i]/q[i]
    xy=[((s-r)*q[i]/(1+b),(b-(s-r)*q[i])/(1+b)) for s,b,_ in pts]
    xy.append((q[i],1-q[i]))
    for j,(s,b,g) in enumerate(pts):
        c=1+b-(s-r)*g
        assert c>0
        (l,y),(h,z)=xy[j:j+2]
        for m in range(2,k+1):
            for a in range(k-m+1):
                result[m]+=(m-1)*comb(a+m-1,m-1)*poly_integral(l,h,y,z,m-2,a)/c
    return result


def gls(p,q,i,k):
    """Condition on the earliest target exponential among k rows.

    In its row success chance is exp(-d*s). Each other row has a
    finite signed sum of exponentials given s. Integrate binomial tails.
    """
    p,q=normalize(p),normalize(q)
    if p[i]==0 or k<1 or len(p)!=len(q):
        raise ValueError('undefined conditional distribution')
    if not q[i]:
        return [F(1)]+[F(0)]*k
    pts=curve(p,q,i)
    d=pts[0][1]
    coeff=[]
    prev=F(0)
    for _,b,g in pts:
        nxt=q[i]/g
        coeff.append((b,nxt-prev))
        prev=nxt
    assert sum(c for _,c in coeff)==q[i] and max([c for _,c in coeff[1:]]+[F(0)])<=0
    moments=[F(1)]
    # rth falling-binomial moment. Count subsets meeting the special row or not.
    mix={F(0):F(1)}
    for r in range(1,k+1):
        special = comb(k-1,r-1)*sum(c*k/(k+d+x) for x,c in mix.items())
        other=F(0)
        if r<k:
            nxt=defaultdict(F)
            for x,c in mix.items():
                for b,a in coeff:
                    nxt[x+b]+=a*c
            mix=nxt
            other = comb(k-1,r)*sum(c*k/(k+x) for x,c in mix.items())
        moments.append(special+other)
    return [F(1)]+[sum((-1)**(r-m)*comb(r-1,m-1)*moments[r] for r in range(m,k+1))
                   for m in range(1,k+1)]


def successive_set(weights,k):
    """Actual successive set law, without replacing it by a product law."""
    q=normalize(weights)
    cur={frozenset():F(1)}
    for _ in range(min(k,sum(v>0 for v in q))):
        nxt=defaultdict(F)
        for s,c in cur.items():
            rem=1-sum(q[j] for j in s)
            for j,v in enumerate(q):
                if v and j not in s:
                    nxt[s|{j}]+=c*v/rem
        cur=nxt
    return cur


def distinct(p,q,i,k):
    """Chance the first target i is among the first k distinct proposal marks."""
    p,q=normalize(p),normalize(q)
    if not p[i] or k<1 or len(p)!=len(q):
        raise ValueError('undefined conditional distribution')
    if not q[i]:
        return F(0)
    c=[max(F(0),p[i]*b/q[i]-a) for a,b in zip(p,q)]
    # One rate-one label competes with the shifted clocks.
    return sum(x for s,x in successive_set([F(1)]+c,k).items() if 0 in s)


def optimum(p,q,k,*,replace):
    """Central optimum by all cuts. Exponential in vocabulary."""
    p,q=normalize(p),normalize(q)
    if not replace:
        law=successive_set(q,k)
    def cut(s):
        miss=(1-sum(q[i] for i in s))**k if replace else sum(v for t,v in law.items() if not t.intersection(s))
        return 1-sum(p[i] for i in s)+1-miss
    return min(cut(s) for n in range(len(q)+1) for s in combinations(range(len(q)),n))


def probabilities(tails):
    return [a-b for a,b in zip(tails,tails[1:]+[F(0)])]


if __name__=='__main__':
    p,q,k=(1,1),(9,1),2
    for i in range(2):
        print(i,*[[str(x) for x in f(p,q,i,k)] for f in (gls,mpfr)],distinct(p,q,i,k))
