import numpy as np

def unit(x):
    return x/np.maximum(np.linalg.norm(x,axis=-1,keepdims=True),1e-12)

def plane(u,mu,b):
    a=unit(u-mu);z=u-b;z=z-(z*a).sum(1)[:,None]*a
    assert np.linalg.norm(z,axis=1).min()>1e-8
    return a,unit(z)

def decomposition(x,r,b):
    g=r@b;c=x@r;n=x@b
    alpha=(c-g*n)/(1-g*g);beta=(n-g*c)/(1-g*g)
    return alpha,beta,x-alpha[:,None]*r-beta[:,None]*b
