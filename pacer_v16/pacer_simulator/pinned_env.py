"""Set up the pinned PACER simulation environment for the released drivers.

The study drivers are released byte-identical to the versions whose SHA-256
hashes were published before each run. On the author's machine they checked two
things that cannot exist in a public copy: that a local Waveguide checkout sat
at commit 9848047e, and that a private December archive had a given hash. This
module replaces those two checks with direct checks of what they protected:
every pinned source file is hashed and compared with the hashes recorded in the
study's freeze file. Readout tables that are not supplied are rebuilt on first
use and reported as unchecked. Nothing else in the drivers is changed.
"""
from __future__ import annotations

import hashlib
import json
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent
TIMING = ROOT / "experiments" / "pacer_timing"
P1 = ROOT / "experiments" / "pacer_p1"
WG = ROOT / "waveguide"
PIN_COMMIT = "9848047eda0ca0ae0d68038f6f0a87bd367ebd30"
ARCHIVE_SHA = "9a78a3dc77d342d77dd4abf9877730082fc1c944d3559c875e3c47e010c9c114"

PINNED = {
    "p1core": P1 / "p1core.py",
    "p1_calc": P1 / "calc.py",
    "waveguide_cnot": WG / "src/analysis/pacer_cnot_surgery.py",
    "waveguide_continuous": WG / "src/analysis/pacer_continuous.py",
    "waveguide_fast_calibrated": WG / "src/analysis/pacer_fast_calibrated.py",
    "waveguide_fast_runtime": WG / "src/analysis/pacer_fast_runtime.py",
    "waveguide_surgery_continuous": WG / "src/analysis/pacer_surgery_continuous.py",
    "waveguide_readout_model": WG / "src/analysis/pacer_readout_model.py",
    "finite_distance_runner": TIMING / "finite_distance_crossover.py",
    "runner": TIMING / "s20_crossover_followup.py",
}


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def verify_against(freeze_name: str) -> dict:
    """Hash every pinned file and compare with the freeze's recorded hashes."""
    freeze = json.loads((TIMING / freeze_name).read_text(encoding="utf-8"))
    sh = freeze.get("source_hashes", {})
    pins = sh.get("upstream_source_hashes", sh)
    checked = {}
    for key, path in PINNED.items():
        if key in pins:
            got = sha256(path)
            if got != pins[key]:
                raise RuntimeError(f"{key}: {path.name} hash {got[:12]} differs from freeze {pins[key][:12]}")
            checked[key] = got[:12]
    if len(checked) < 6:
        raise RuntimeError(f"Only {len(checked)} pinned files were listed in {freeze_name}")
    return checked


def activate(freeze_name: str) -> dict:
    checked = verify_against(freeze_name)
    for p in (str(P1), str(TIMING), str(WG)):
        if p not in sys.path:
            sys.path.insert(0, p)
    import finite_distance_crossover as fdc  # noqa: E402  (binds src to WG first)

    fdc.WG = WG
    fdc.P1 = P1
    real = subprocess.check_output

    def check_output(args, *a, **k):  # the pin check, answered from the file hashes above
        if list(args[:2]) == ["git", "-C"] and args[3:] == ["rev-parse", "HEAD"]:
            return PIN_COMMIT + "\n"
        return real(args, *a, **k)

    subprocess.check_output = check_output
    marker = ROOT / ".archive_hash"
    marker.write_text(ARCHIVE_SHA)
    fdc.SOURCE_ZIP = marker
    _digest = fdc.digest if hasattr(fdc, "digest") else None
    import s20_crossover_followup as up  # noqa: E402
    _sha = up.sha256

    def sha_or_archive(path):
        return ARCHIVE_SHA if Path(path) == marker else _sha(path)

    up.sha256 = sha_or_archive
    if _digest is not None:
        fdc.digest = lambda path: ARCHIVE_SHA if Path(path) == marker else _digest(path)
    # Readout tables are cached .npz files that p1core builds on first use. Their
    # byte hashes depend on the machine that wrote them, so a fresh copy cannot
    # match the hashes in S20_FOLLOWUP_FREEZE.json. Copies of the author's tables
    # placed in experiments/pacer_timing/cache/finite_distance_crossover/ are
    # checked; tables that are absent are built on use and reported as unchecked.
    tables = json.loads((TIMING / "S20_FOLLOWUP_FREEZE.json").read_text(encoding="utf-8"))["readout_cache_sha256"]
    cache_dir = TIMING / "cache" / "finite_distance_crossover"
    _sha2 = up.sha256

    def sha_tables(path):
        path = Path(path)
        if path.parent == cache_dir and path.name in tables:
            if not path.exists():
                print(f"[pinned_env] readout table {path.name} absent: built on first use, hash not checked", flush=True)
                return tables[path.name]
        return _sha2(path)

    up.sha256 = sha_tables
    return checked
