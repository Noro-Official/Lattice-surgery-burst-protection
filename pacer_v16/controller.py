"""Causal reference implementation for the isolated syndrome track model, small m."""
import numpy as np
class Controller:
 def __init__(self,m,p,threshold,minimum,deadline):
  self.s=np.arange(1<<m)
  self.bits=(self.s[:,None]>>np.arange(m))&1
  self.parity=self.bits.sum(1)%2
  self.flips=[self.s^(3<<j) for j in range(m-1)]
  self.pr=np.ones(len(self.s))/len(self.s)
  self.report=0; self.t=0
  self.p,self.threshold,self.minimum,self.deadline=p,threshold,minimum,deadline
 def update(self,delta,q):
  """Supply zero at t=0, then the bit mask of changed reports. Return action, correction, posterior error."""
  if self.t>=self.deadline or not 0<=q<=.5 or (self.t==0 and delta!=0):raise ValueError()
  if self.t:
   for idx in self.flips:self.pr=(1-self.p)*self.pr+self.p*self.pr[idx]
  self.report^=int(delta)
  dist=self.bits[self.s^self.report].sum(1)
  self.pr*=q**dist*(1-q)**(self.bits.shape[1]-dist)
  self.pr/=self.pr.sum();self.t+=1
  odd=self.pr@self.parity;risk=min(odd,1-odd)
  return self.t>=self.deadline or (self.t>=self.minimum and risk<=self.threshold),int(odd>.5),risk

if __name__=='__main__':
 # Same recursion vectorized for reproducible generated measurements. Stop readings use only prefixes.
 rng=np.random.default_rng(935601)
 m,p,N,T=6,.0043,4096,40
 ctrl=Controller(m,p,.001,6,T)
 b=ctrl.bits; state=rng.integers(0,len(b),N)
 truth=ctrl.parity[state];pr=np.ones((N,len(b)))/len(b)
 first=None;prev=0;hit=np.zeros(N,int);R=[];E=[]
 for t in range(T):
  q=.0092+(1-2*.0092)*.16*np.exp(-(t+2)/30)
  if t:
   for j,idx in enumerate(ctrl.flips):
    state^=(rng.random(N)<p).astype(int)*(3<<j)
    pr=(1-p)*pr+p*pr[:,idx]
  raw=state^((rng.random((N,m))<q)@(1<<np.arange(m)))
  if first is None:first=raw.copy()
  report=raw^first
  d=b.sum(1)[ctrl.s[None,:]^report[:,None]]
  pr*=q**d*(1-q)**(m-d);pr/=pr.sum(1,keepdims=True)
  odd=pr[:,ctrl.parity==1].sum(1);risk=np.minimum(odd,1-odd)
  stop,bit,r=ctrl.update(report[0]^prev,q);prev=report[0]
  assert abs(r-risk[0])<1e-11
  hit[(hit==0)&(((risk<=.001)&(t>=5))|(t==T-1))]=t+1
  R.append(risk);E.append((odd>.5)!=(truth^ctrl.parity[first]))
 R=np.array(R);E=np.array(E);sel=(hit-1,np.arange(N))
 loss=R+.001*np.arange(1,T+1)[:,None]
 k=loss.mean(1).argmin();v=loss[k]-loss[sel]
 print('N, best fixed t, adaptive mean t, risk, mistakes, deadline count',N,k+1,hit.mean(),R[sel].mean(),E[sel].sum(),sum(hit==T))
 print('fixed, adaptive, gain, paired SE',loss[k].mean(),loss[sel].mean(),v.mean(),v.std(ddof=1)/np.sqrt(N))
