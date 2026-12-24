"""Outline 3.6. Predictions use frozen Train moments and clean margins only."""
import numpy as np
from scipy.integrate import quad
from scipy.signal import correlate
from scipy.special import erf, expit, ndtr, roots_legendre


def gaussian_flip(b0,bk,v0,vk,c):
    """Opposite signs of two Gaussian margins, with zero classified positive."""
    if v0==0 and vk==0:return float((b0>=0)!=(bk>=0))
    if v0==0:return ndtr((-bk if b0>=0 else bk)/np.sqrt(vk))
    if vk==0:return ndtr((-b0 if bk>=0 else b0)/np.sqrt(v0))
    a,b=-b0/np.sqrt(v0),-bk/np.sqrt(vk)
    r=np.clip(c/np.sqrt(v0*vk),-1.,1.)
    if r>=1-1e-12:return abs(ndtr(a)-ndtr(b))
    if r<=-1+1e-12:return 1-abs(ndtr(a)+ndtr(b)-1)
    # Integrate the correlation derivative of the bivariate CDF, r = sin(t).
    def kernel(t):
        return np.exp(-.5*(b*b+((a-b*np.sin(t))/np.cos(t))**2))
    area=quad(kernel,0,np.arcsin(r),epsabs=1e-11,epsrel=1e-11)[0]
    return np.clip(ndtr(a)*ndtr(-b)+ndtr(-a)*ndtr(b)-area/np.pi,0,1)


def train_predictions(b0,bk,v0,vk,c,scale):
    """Project first, then average the 19 middle stages of each path."""
    flip=np.vectorize(gaussian_flip,otypes=[float])(b0,bk,v0,vk,c)
    r=np.divide(c,np.sqrt(v0*vk),out=np.zeros_like(c),where=vk>0).clip(-1,1)
    # Integrate the normal expectation in 3.6.3 on [-10,10] in standard units.
    z,w=roots_legendre(288)
    z*=10
    w*=10*np.exp(-.5*z*z)/np.sqrt(2*np.pi)
    logits=scale[:,None]*(b0[:,None]+np.sqrt(v0[:,None])*z)
    p=expit(logits)
    weight=(p@w)*(expit(-logits)@w)
    diff=ndtr(z)-ndtr((r/np.sqrt(2-r*r))[...,None]*z)
    drop=np.einsum('akdj,dj->akd',diff,p*w)/weight
    return flip.mean(1),drop.mean(1)


def pair_drop(x,scale,beta,s):
    """All unordered clean pairs, with the exact off-diagonal normalization.

    Write Phi(-t) = (1-erf(t/sqrt(2)))/2. Sorted weights give the constant
    term exactly. For the smooth odd term, interpolate the margin distribution
    and its p-weighted version on one grid. Their cross-correlation groups
    all signed weight differences by gap, reused for every path and stage.
    """
    x=np.sort(x)
    n=len(x)
    if n<2:raise ValueError('At least two clean margins required')
    if x[0]==x[-1]:return np.zeros_like(beta)
    p=expit(scale*x)
    q=expit(-scale*x)
    W=p.sum()*q.sum()-p@q
    if W<=0:raise ValueError('No positive-negative pair mass')
    p=p-p.mean()
    mass=(2*np.arange(n)-n+1)@p
    # Deterministic: preserved order, complete reversal, or all tied.
    result=mass*(1-np.sign(beta))/(2*W)
    live=s>0
    if not live.any():return result
    slopes=beta[live]/(2*s[live])
    width=x[-1]-x[0]
    # Eight-point Lagrange interpolation, <=1/50 step in the erf argument.
    bins=max(1024,int(np.ceil(50*width*np.max(np.abs(slopes)))))
    u=(x-x[0])*(bins/width)
    left=np.floor(u).astype(int)
    t=u-left+3
    counts=np.zeros(bins+8)
    weights=np.zeros_like(counts)
    for j in range(8):
        a=np.ones_like(t)
        for k in range(8):
            if k!=j:a*=(t-k)/(j-k)
        counts+=np.bincount(left+j,weights=a,minlength=len(counts))
        weights+=np.bincount(left+j,weights=a*p,minlength=len(counts))
    corr=correlate(weights,counts,mode='full',method='fft')
    mid=len(counts)-1
    signed=corr[mid+1:]-corr[:mid][::-1]
    gaps=np.arange(1,mid+1)*(width/bins)
    result[live]=(mass-erf(slopes[:,None]*gaps)@signed)/(2*W)
    return result.clip(0,1)


def test_predictions(clean,b0,bk,beta,s2,scale):
    """Aggregate each finding separately to bound memory for NIH Test."""
    variance=(beta-1)**2*clean.var(0)+s2
    flip=np.empty_like(beta)
    drop=np.empty_like(beta)
    for d,x in enumerate(clean.T):
        slope=beta[...,d]
        sd=np.sqrt(s2[...,d])
        drop[...,d]=pair_drop(x,scale[d],slope,sd)
        sign=x>=0
        centered=x-b0[d]
        for a in range(len(slope)):
            mean=bk[a,:,d,None]+slope[a,:,None]*centered
            live=sd[a]>0
            z=mean[live]/sd[a,live,None]
            flip[a,live,d]=ndtr(np.where(sign,-z,z)).mean(1)
            flip[a,~live,d]=((mean[~live]>=0)!=sign).mean(1)
    return variance.mean(1),flip.mean(1),drop.mean(1)
