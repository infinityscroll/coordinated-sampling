"""Numpy bridge for the CPU transition kernel."""
from pathlib import Path
import ctypes as ct
import numpy as np

MAX = 8
WIDTH = MAX*(MAX+1)//2
here=Path(__file__).resolve().parent

def tails(weights,columns,h=.15):
    x=np.require(weights,dtype='float64',requirements=['C','A'])
    i=np.require(columns,dtype='int32',requirements=['C','A'])
    if x.ndim<2 or x.shape[-2]!=2 or x.shape[:-2]!=i.shape or x.shape[-1]>2**30 or i.size>=2**31:
        raise ValueError('Need weights (...,2,V), column indices (...)')
    y=np.empty(i.shape+(2,WIDTH),dtype=np.float64)
    lib=ct.CDLL(str(here/'transitions.so'))
    f=lib.survive
    f.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_void_p]
    f.restype=ct.c_int
    err=f(i.size,x.shape[-1],x.ctypes.data,i.ctypes.data,h,y.ctypes.data)
    if err:raise ValueError('invalid input; row (one-based) or setup',err)
    if not np.all(np.isfinite(y)):raise ArithmeticError('nonfinite transition')
    return y

def width(t,k):
    if not 1<=k<=MAX:raise ValueError(k)
    return t[..., k*(k-1)//2:k*(k+1)//2]

def all_tokens(p,q,k,h=.15):
    p,q=[np.require(x,dtype='float64',requirements=['C','A']) for x in (p,q)]
    if p.ndim!=1 or q.shape!=p.shape or len(p)>=2**31: raise ValueError('equal vectors required')
    x,y=np.zeros_like(p),np.zeros_like(p)
    func=ct.CDLL(str(here/'one_step.so')).match_all
    func.argtypes=[ct.c_int,ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_void_p,ct.c_void_p]
    func.restype=ct.c_int
    if func(p.size,k,p.ctypes.data,q.ctypes.data,h,x.ctypes.data,y.ctypes.data):
        raise ValueError('unsupported inputs')
    return x,y

def distinct4(p,q,step=.18,direct=False,token=None):
    p,q=[np.require(x,dtype='float64',requirements=['C','A']) for x in (p,q)]
    if p.ndim!=1 or q.shape!=p.shape or len(p)>=2**31-2: raise ValueError('equal vectors required')
    out=np.zeros_like(p)
    mode=int(direct)
    if token is not None:
        if not 0<=token<len(p):raise ValueError(token)
        mode=token+2
    f=ct.CDLL(str(here/'distinct.so')).distinct4
    f.argtypes=[ct.c_int,ct.c_void_p,ct.c_void_p,ct.c_double,ct.c_int,ct.c_void_p]
    f.restype=ct.c_int
    if f(len(p),p.ctypes.data,q.ctypes.data,step,mode,out.ctypes.data):raise ValueError('unsupported inputs')
    return out if token is None else out[token]
