"""Single-sideband spur estimates for programmable guards."""
from __future__ import annotations

import math


def spur_dBc(deltaJ_over_J: float, Q_loaded: float) -> float:
    """Return the single-sideband spur level (dBc).

    The estimate follows a conservative single-tone modulation picture with the
    familiar ``20 log10(m)`` scaling in modulation depth ``m`` and
    ``-10 log10(Q)`` suppression from the resonator linewidth.  We guard against
    zero/negative inputs by flooring the modulation magnitude and the quality
    factor before taking the logarithm.
    """

    m = float(deltaJ_over_J)
    q = float(Q_loaded)
    if not math.isfinite(m) or not math.isfinite(q):
        raise ValueError("spur_dBc expects finite modulation depth and Q")
    magnitude = max(abs(m), 1e-12)
    q_safe = max(q, 1.0)
    return 20.0 * math.log10(magnitude) - 10.0 * math.log10(q_safe)


__all__ = ["spur_dBc"]

