import re, glob, numpy as np
rows={}
for f in glob.glob("grid2.out"):
    for l in open(f):
        m=re.search(r"m=(\d+) p=([\d.]+) tau=(\d+) n_faultfree=(\S+) n_faults=(\S+)",l)
        if not m or m.group(5)=="None": continue
        rows[(int(m.group(1)),float(m.group(2)),float(m.group(3)))]=(float(m.group(4)),float(m.group(5)))
conv={}
for l in open("genie.out"):
    m=re.search(r"tau=(\d+) p=([\d.]+) eps=\S+ genie_converse_n=(\d+)",l)
    if m: conv[float(m.group(1))]=int(m.group(3))
taus=[1000,3000,10000,30000]; ms=sorted(set(k[0] for k in rows if k[1]==0.05))
out=["\\begin{tabular}{r"+"r"*len(taus)+"}","$\\tau$ & "+" & ".join(f"{t:,}".replace(",","{,}") for t in taus)+"\\\\","\\colrule"]
n0=[rows.get((2,0.05,float(t)),(None,None))[0] for t in taus]
out.append("$n_0$ & "+" & ".join(f"{x:.0f}" if x else "---" for x in n0)+"\\\\")
out.append("$n_{\\rm win}$, $m=2$ & "+" & ".join({1000:"504",3000:"1152",10000:"2892"}.get(t,"---") for t in taus)+"\\\\")
out.append("$n_{\\rm conv}$ & "+" & ".join(f"{conv[t]}" if t in conv else "---" for t in taus)+"\\\\")
for mm in ms:
    cells=[];prev=None
    for t in taus:
        v=rows.get((mm,0.05,float(t)))
        if v is None: cells.append("---"); prev=None; continue
        n=v[1]; s=f"{n:.0f}"
        if prev: s+=f" ({np.log(n/prev[1])/np.log(t/prev[0]):.2f})"
        cells.append(s); prev=(t,n)
    out.append(f"$m={mm}$ & "+" & ".join(cells)+"\\\\")
out.append("\\end{tabular}")
open("tab_scr.tex","w").write("\n".join(out)+"\n"); print("\n".join(out))
