"""Scrambling number Lambda = p^{3/2} tau / (c L) for published burst recovery times.
Cycle time ~1 us (Willow-class QEC; Kurilovich et al. 2025 quote ~1 us, 944 ns cycle-matched).
p: seam-fault rate per edge per round. Background = 0.0043 (this paper's circuit). c = 1 (fully ambiguous onset, q0=1/2)."""
import numpy as np
cyc=1.0e-6
cases=[("McEwen 2022, no gap engineering, T1 burst",25e-3),
       ("McEwen 2024, weakly gap-engineered, T1 (supplement)",8.5e-3),
       ("Kurilovich 2025, gap-engineered, frequency shifts",1.0e-3),
       ("Pinckney 2026, JJ gap-engineered, T1",100e-6),
       ("Kurilovich 2025, gap-engineered, T1 burst",35e-6),
       ("Li 2025, flipmon, recombination",36e-6)]
for eps in (0.02,1e-3,1e-6):
    L=np.log(1/(2*eps)); print(f"\neps={eps:g}  L={L:.2f}")
    for name,t in cases:
        tau=t/cyc
        row=[p**1.5*tau/L for p in (0.0043,0.02,0.05)]
        print(f"  {name:55s} tau={tau:8.0f}  Lambda(p=.0043,.02,.05)= "+"  ".join(f"{x:7.3g}" for x in row))
print("\nLambda=1 at p=0.0043 needs tau =",{e:round(np.log(1/(2*e))/0.0043**1.5) for e in (0.02,1e-3,1e-6)})
