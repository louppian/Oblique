"""Vector operations and plane projections shared by the analyses."""
import numpy as np

def norm(x):return np.linalg.norm(x,axis=-1)
def unit(x):return x/np.maximum(norm(x)[...,None],1e-14)
def angle(c):return np.degrees(np.arccos(np.clip(c,-1,1)))
def rms(x):return np.sqrt((x*x).mean(0))

def basis(x,y):
    a=unit(x)
    z=y-(a*y).sum(-1,keepdims=True)*a
    assert norm(z).min()>1e-10
    return a,unit(z)

def components(x,b,w):
    r=unit(x.mean(0))
    g=unit(b-(b@r)*r)
    a,c=basis(x-x.mean(0),x-b)
    return (r,g,r@w.T,g@w.T),(a,c,a@w.T,c@w.T)

def movement(delta,plane,length):
    a,c,aw,cw=plane
    if a.ndim==1:
        p,q=delta@a,delta@c
    else:
        p,q=np.einsum('ij,ij->i',delta,a),np.einsum('ij,ij->i',delta,c)
    pro=np.hypot(p,q)
    ext=np.sqrt(np.maximum(0,norm(delta)**2-pro**2))
    cos=np.clip(np.hypot(aw,cw)/length,0,1)
    return p[:,None]*aw+q[:,None]*cw,pro,ext,cos

def project(M,h):
    return np.einsum('di,...ij,dj->...d',h,M,h,optimize=True)

def trajectory(means):
    """Mean directions, concentrations and forward arcs including the clean step."""
    directions=unit(means)
    dot=(directions[:-1]*directions[1:]).sum(1)
    tangent=directions[1:]-dot[:,None]*directions[:-1]
    arc=np.where(norm(tangent)>1e-12,np.arccos(dot.clip(-1,1)),0)
    return dict(directions=directions,concentration=norm(means),tangent=unit(tangent),arc=arc)
