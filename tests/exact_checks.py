"""Exact finite checks. Does not import the C++ kernels or numpy."""
from fractions import Fraction as F
from itertools import product
from random import Random
from math import comb
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'src'))
from exact import normalize, distinct, gls, mpfr, optimum, probabilities, successive_set


def binary_mpfr(p,q,i,k):
    # Independent derivation on two labels. Given a target winner i, the
    # other label's base first time must exceed its target threshold. Given
    # l of k draft marks equal i, their first rank r follows a finite urn law.
    # Conditional on that rank, average the clock constraint. This formula
    # uses no quadrature, breakpoints or moments from the main derivation.
    x,y=p[i],q[i]
    if not y:return [F(1)]+[F(0)]*k
    if y==1:return [F(1)]*(k+1)
    assert x
    # q is the rate of the draft clock for this label. If i's first
    # draft arrival is at t, the other label must not arrive before c*t
    # for i to win the target race.
    c=y*(1-x)/(x*(1-y))
    counts=[F(0)]*(k+1)
    if c<=1:
        # When the first i occurs at rank r, preceding times are
        # independent uniforms on [0,t] before sorting.
        for r in range(1,k+1):
            win=y*((1-y)*(1-c))**(r-1)
            for a in range(k-r+1):
                counts[a+1]+=win*comb(k-r,a)*y**a*(1-y)**(k-r-a)/x
    else:
        # First symbol has to be i. Condition on its time t. There is
        # a silent interval of length (c-1)t for the competing process.
        # Integrate over t to arrive at geometric many consecutive i's,
        # then continue iid with the original Bernoulli parameter.
        rate=(c-1)*y
        kill=1+(1-y)*(c-1)
        for r in range(1,k+1):
            prob=(rate/(rate+kill))**(r-1)
            if r<k:prob*=kill/(rate+kill)
            for a in range(k-r+1):
                counts[r+a]+=prob*comb(k-r,a)*y**a*(1-y)**(k-r-a)
    return [F(1)]+[sum(counts[m:]) for m in range(1,k+1)]


def test(p,q,k):
    p,q=normalize(p),normalize(q)
    law=successive_set(q,k)
    h=[sum(x for s,x in law.items() if i in s) for i in range(len(p))]
    g=pfr=d=F(0)
    checks=0
    for i,x in enumerate(p):
        if not x:continue
        u=gls(p,q,i,k)
        v=mpfr(p,q,i,k)
        z=distinct(p,q,i,k)
        if len(p)==2:
            assert v==binary_mpfr(p,q,i,k),(p,q,k,i,v,binary_mpfr(p,q,i,k))
        assert min(probabilities(u))>=0 and min(probabilities(v))>=0
        assert all(b>=a for a,b in zip(u,v)) and z>=v[1]
        assert z<=1 and x*z<=h[i]
        if h[i]:assert z*(x+h[i]-x*h[i])>=h[i]
        # If marginal law is iid, then each unconditional count tail
        # is bounded by the appropriate Binomial tail.
        for r in range(1,k+1):
            assert x*v[r]<=sum(comb(k,l)*q[i]**l*(1-q[i])**(k-l) for l in range(r,k+1))
        g+=x*u[1];pfr+=x*v[1];d+=x*z;checks+=k
    ai=optimum(p,q,k,replace=True);ad=optimum(p,q,k,replace=False)
    assert (1-F(k,k+1)**k)*ai<=pfr<=ai<=ad
    assert ad/2<=d<=ad
    assert g<=pfr<=d
    return checks


def minimax():
    # For two independent uniform subsets, exact finite mean collision
    # upper bound (common priority order) and exact mean central score.
    for k in (1,2,4,8):
        for a in (10,100,1000):
            b=k*a;n=100*a**3*b
            # Exact conditional ratio on the singleton-intersection event.
            # At most P(X>=2)<= E[X(X-1)]/2 accounts for all other hits.
            opt=1-(1-F(1,b))**k
            upper=1-F(comb(b-1,k),comb(a+b-1,k))
            upper/=a
            # E X = a*b/n. P(X=1) >= E X-E X(X-1).
            r=F((a-1)*(b-1),n-1)
            ratio=(upper+r/(2*(1-r)))/opt
            assert 1-F(k,k+1)**k<=ratio
            print('two sets',k,a,'upper',float(ratio),'limit',float(1-F(k,k+1)**k))


def exchange():
    # For each finite ordered set of times, directly sum over *all* iid
    # marks. Optional extra point wins after cutoff and makes later marks
    # irrelevant. Compare first k to every k-subset, all hit thresholds.
    from itertools import combinations
    from math import prod
    count=0
    for p,q in [([2,3,5],[8,4,1]),([5,0,1],[1,2,7]),([2,1],[1,5])]:
        labels=range(len(q))
        times=[1,7,11,17,23,29]
        for k in [1,2,3,4]:
            choices=list(combinations(range(len(times)),k))
            u=[[[0]*k for _ in labels] for _ in choices]
            for marks in product(labels,repeat=len(times)):
                scores=[F(z*q[j],p[j]) if p[j] else F(10**6) for z,j in zip(times,marks)]
                if min(scores)>10000:continue
                win=marks[scores.index(min(scores))]
                wt=prod(q[j] for j in marks)
                for idx,s in enumerate(choices):
                    c=sum(marks[j]==win for j in s)
                    for r in range(c):u[idx][win][r]+=wt
            for other in u[1:]:
                for i in labels:
                    for r in range(k):
                        assert u[0][i][r]>=other[i][r]
                        count+=1
    return count


if __name__=='__main__':
    if not __debug__:raise RuntimeError('checks require assertions')
    pairs=checks=0
    for a,b in product(range(1,8),repeat=2):
        for k in range(1,9):
            checks+=test([a,8-a],[b,8-b],k);pairs+=1
    for p,q in product([v for v in product(range(3),repeat=3) if any(v)],repeat=2):
        for k in (1,2,3,4):
            checks+=test(p,q,k);pairs+=1
    rng=Random(917)
    for i in range(160):
        n=rng.randrange(4,8)
        p,q=([rng.randint(0,10) for _ in range(n)] for j in range(2))
        if not sum(p) or not sum(q):raise AssertionError('seed')
        k=rng.randrange(1,min(6,n)+1)
        checks+=test(p,q,k);pairs+=1
    print('pairs including widths',pairs,'conditional inequalities',checks)
    print('finite exchange checks',exchange())
    minimax()
