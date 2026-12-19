"""Held-out latency vs subsequent target assignment in retrospective MAIN windows."""
import numpy as np,sys
from pathlib import Path
def extract(base):
 a=np.loadtxt('replay/events.csv',delimiter=',')
 summaries=[]
 import csv
 lookup={Path(r['member']).stem:r['packed_file'] for r in csv.DictReader(open(base/'members.tsv'),delimiter=chr(9))}
 for (i,t,*rest),row in zip(a,csv.DictReader(open('replay/burst_windows.csv'))):
  x=np.memmap(base/lookup[row['acquisition']],mode='r',dtype='<u4')
  w=(~x[int(t):int(t)+520,None]>>np.array([0,1,2,18,23]))&1
  y=w.reshape(26,20,5).mean(axis=1)
  assert np.allclose(y[[0,5,24],0],np.array(rest)[1:])
  summaries.append(np.r_[i,t,y[:-1,1:].mean(axis=1),y[1:,0]])
 np.savetxt('windows16.csv',summaries,delimiter=',',fmt='%.7g')
if len(sys.argv)>1:extract(Path(sys.argv[1]))
a=np.loadtxt('windows16.csv',delimiter=',')
ids=a[:,0].astype(int)
# First crossing after anchor, with a 50 ms limit. Outcomes are in the NEXT 2 ms.
def stop(w,h):
 ok=w<=h
 return np.where(ok.any(1),ok.argmax(1),24)
w,y=a[:,2:27],a[:,27:]
j=np.arange(len(y))
def score(k):return np.stack([2*(k+1),y[j,k]],axis=1)
rules=[score(np.full(len(y),u)) for u in range(25)]+[score(stop(w,h)) for h in np.arange(0,41)/80]
files=np.unique(ids)
A=np.array([np.mean(np.array(rules)[:,ids==i,:],axis=1) for i in files])
train,test=A[files%2==0],A[files%2==1]
print('train test files',len(train),len(test),'test windows',sum(ids%2==1))
cost=.005
loss=lambda a:a[...,1]+cost*a[...,0]
L=loss(train.mean(0));k=L[:25].argmin();r=25+L[25:].argmin()
print('fixed ms, threshold',2*(k+1),(r-25)/80)
for z in [k,r]:
 print('test ms, ground, loss',*test[:,z].mean(0),loss(test[:,z]).mean())
d=loss(test[:,k])-loss(test[:,r])
print('fixed minus adaptive',d.mean(),np.quantile(np.random.default_rng(98426).choice(d,(20000,len(d))).mean(1),[.025,.975]))
