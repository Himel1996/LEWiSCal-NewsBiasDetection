"""Prospectively specified paired event-cluster inference; does not load effects."""
import numpy as np
from scipy.stats import t

def cluster_mean_inference(values,events,n_boot=10000,seed=73091):
 values=np.asarray(values,float);events=np.asarray(events);assert len(values)==len(events) and len(values)>1
 assert np.isfinite(values).all();unique,inverse=np.unique(events,return_inverse=True);G=len(unique);assert G>=2
 n=len(values);mu=values.mean();sizes=np.bincount(inverse);sums=np.bincount(inverse,weights=values)
 scores=sums-sizes*mu
 # Intercept-only event-cluster sandwich (CR1), t reference with G-1 df.
 variance=(G/(G-1))*np.sum(scores**2)/(n*n);se=float(np.sqrt(variance))
 if se==0:p=1. if mu==0 else 0.
 else:p=float(2*t.sf(abs(mu/se),df=G-1))
 rng=np.random.default_rng(seed);draws=rng.integers(G,size=(n_boot,G));boot=sums[draws].sum(1)/sizes[draws].sum(1)
 lo,hi=np.quantile(boot,[.025,.975]);event_means=sums/sizes
 return dict(n=n,events=G,mean=float(mu),cluster_se=se,p_cluster_t=p,ci95_lo=float(lo),ci95_hi=float(hi),equal_event_weighted_mean=float(event_means.mean()),small_cluster_flag=G<30,max_cluster_size=int(sizes.max()))

def holm_adjust(p_values):
 p=np.asarray(p_values,float);assert np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
 order=np.argsort(p);out=np.empty(len(p));last=0.
 for k,i in enumerate(order):last=max(last,min(1.,(len(p)-k)*p[i]));out[i]=last
 return out
