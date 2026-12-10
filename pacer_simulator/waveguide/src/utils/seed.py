"""
Seed derivation utilities

Purpose
- Deterministically derive per-worker/per-chunk seeds from a root seed.

Public API
- derive_seed(root_seed, *labels) -> int
"""

from __future__ import annotations

import hashlib

from .provenance import register_rng_seed


def derive_seed(root_seed: int, *labels: str) -> int:
    """Return a deterministic 32-bit seed from root_seed and labels.

    Combines the root seed and labels using blake2b and folds into a 32-bit integer suitable
    for RNG seeding across libraries.
    """
    root_value = int(root_seed)
    register_rng_seed("root_seed", root_value)
    h = hashlib.blake2b(digest_size=8)
    h.update(str(root_value).encode("utf-8"))
    for lab in labels:
        h.update(b"|")
        h.update(str(lab).encode("utf-8"))
    val = int.from_bytes(h.digest(), "big")
    derived = val & 0xFFFF_FFFF
    key = "derive_seed"
    if labels:
        key = f"{key}:" + "|".join(str(label) for label in labels)
    register_rng_seed(key, derived)
    return derived
