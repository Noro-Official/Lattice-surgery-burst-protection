"""
Waveguide-HPC core package.

Purpose
- Provide package metadata and a tiny helper for debugging versions.

Import policy
- Importing `src` MUST be lightweight (<10 ms) and must NOT import heavy
  dependencies (QuTiP/Meep/Stim/PyMatching). Keep it side-effect free.
"""

__all__ = ["__version__", "get_versions"]

# Semantic version of the source package. Bump alongside meaningful API changes.
__version__ = "0.1.0"

def get_versions() -> dict:
    """Return a minimal, dependency-light version snapshot for debugging.

    Returns
    - dict with keys like {"python": ..., "platform": ...}. Avoid heavy imports.
    """
    import sys
    import platform

    return {
        "python": sys.version.split()[0],
        "platform": platform.platform(),
        "package": __version__,
    }
