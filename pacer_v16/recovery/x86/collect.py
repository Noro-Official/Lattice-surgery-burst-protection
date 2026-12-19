import glob,os,sys
root=os.path.dirname(os.path.abspath(__file__))
rows=[];errs=[]
for f in sorted(glob.glob(os.path.join(root,'out','jobs','*'))):
    b=os.path.basename(f)
    if b.endswith('.err'): errs.append(b); continue
    for l in open(f).read().splitlines():
        rows.append((b.split('_')[0] if not b.startswith('hold_seam') else 'seam', l))
filt=sys.argv[1] if len(sys.argv)>1 else ''
for k,l in sorted(rows,key=lambda x:(x[0],[float(t) if t.replace('.','',1).isdigit() else 0 for t in x[1].split()[:5]])):
    if filt in k: print(k,'|',l)
print('rows',len(rows),'errors',errs)
