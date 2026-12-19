"""Witness geometry of the static-protection layouts (Sec. Relation to static protection).
Usage: python3 witness_geometry.py <path to pacer_simulator/experiments/pacer_p1> (from the public simulator repository).
Prints, for type-blind seam bands of width b at d=9, the sites in the band split into witnesses by layer and non-witness checks."""
import sys, numpy as np
sys.path.insert(0, sys.argv[1]); sys.path.insert(0, sys.argv[1]+"/../../waveguide")
import warnings; warnings.filterwarnings("ignore")
import p1core as p
d=9; G=p.cw.geometry(d); role=G["role"]; el=p.eligible(d); td=p.typed_depth(d); sd=p.cw.seam_distance(d)
wit=el&(td>=1)&(td<99)
print("witnesses (measured type in some merge):",wit.sum(),"non-witness eligible:",(el&~wit).sum())
print("b | band sites | witnesses in band (depth<=1..8 breakdown) | non-witness in band | max witness depth covered fully")
for b in range(1,14):
    band=el&((sd["zz"]<=b)|(sd["xx"]<=b))
    w_in=band&wit; nw=band&~wit
    hist=[int((w_in&(td==k)).sum()) for k in range(1,9)]
    full=max([k for k in range(0,9) if all(((band|~(td==j))[el&(td==j)]).all() for j in range(1,k+1))],default=0)
    print(b,int(band.sum()),hist,int(nw.sum()),full)
