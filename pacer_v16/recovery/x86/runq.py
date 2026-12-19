# usage: runq.py listfile N [script]  -- runs each line as args to script; one output file per job; resumable
import sys,os,subprocess,hashlib,time
from concurrent.futures import ThreadPoolExecutor
lst,N=sys.argv[1],int(sys.argv[2]); script=sys.argv[3] if len(sys.argv)>3 else 'hold.py'
root=os.path.dirname(os.path.abspath(__file__)); wd=os.path.join(root,'v14work')
od=os.path.join(root,'out','jobs'); os.makedirs(od,exist_ok=True)
PY=os.path.join(root,'venv','Scripts','python.exe')
jobs=[l.split() for l in open(lst) if l.strip() and not l.startswith('#')]
def run(a):
    tag=script.replace('.py','')+'_'+'_'.join(a)
    f=os.path.join(od,tag+'.txt')
    if os.path.exists(f) and open(f).read().strip(): return
    t=time.time()
    r=subprocess.run([PY,script,*a],cwd=wd,capture_output=True,text=True)
    out=r.stdout if r.returncode==0 else ''
    if out.strip(): open(f,'w').write(out.rstrip()+' t=%.0fs\n'%(time.time()-t))
    else: open(f+'.err','w').write(r.stdout+r.stderr)
with ThreadPoolExecutor(N) as ex: list(ex.map(run,jobs))
