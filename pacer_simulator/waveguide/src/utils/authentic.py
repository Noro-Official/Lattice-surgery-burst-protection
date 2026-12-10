"""Artifact authenticity and provenance scanners."""
from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any, Dict, Iterable, List, Mapping, Sequence

try:  # Optional heavy dependency: metadata extraction for parquet
    import pyarrow.parquet as pq  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised when pyarrow missing
    pq = None  # type: ignore[assignment]


_BOOL_TRUE = {"1", "true", "yes", "on"}
_BOOL_FALSE = {"0", "false", "no", "off"}
_CODE_HASH_RE = re.compile(r"[0-9a-f]{7,40}")


def _coerce_optional_bool(value: Any) -> bool | None:
    """Best-effort conversion of ``value`` into ``True``/``False``/``None``."""

    if isinstance(value, bool):
        return value
    if value is None:
        return None
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    text = str(value).strip()
    if not text:
        return None
    lowered = text.lower()
    if lowered in _BOOL_TRUE:
        return True
    if lowered in _BOOL_FALSE:
        return False
    return None


def _decode_metadata(payload: Mapping[Any, Any]) -> Dict[str, str]:
    """Decode ``pyarrow`` metadata mapping into a ``str`` → ``str`` dictionary."""

    decoded: Dict[str, str] = {}
    for key, value in payload.items():
        if isinstance(key, bytes):
            key = key.decode("utf-8", errors="ignore")
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        decoded[str(key)] = str(value)
    return decoded


def _iterable_strings(value: Any) -> List[str]:
    """Return ``value`` as a list of ``str`` when it behaves like a sequence."""

    if isinstance(value, (str, bytes)) or value is None:
        return []
    if isinstance(value, Sequence):
        return [str(item) for item in value if item]
    return []


def _norm_code_hash(value: Any) -> str | None:
    """Normalize a git/code hash into a compact, comparable form."""

    if value is None:
        return None
    if isinstance(value, bytes):
        value = value.decode("utf-8", errors="ignore")
    text = str(value).strip().lower()
    if not text:
        return None
    if text in {"no-git-sha", "dev"}:
        return text
    match = _CODE_HASH_RE.search(text)
    if not match:
        return None
    token = match.group(0)
    return token[:10] if len(token) > 10 else token


def _normalize_provenance(raw: Mapping[str, Any]) -> Dict[str, Any]:
    """Coerce provenance fields into trimmed ``str``/``bool`` entries."""

    normalized: Dict[str, Any] = {}
    for key, value in raw.items():
        if isinstance(value, bytes):
            value = value.decode("utf-8", errors="ignore")
        if key == "strict":
            normalized[key] = bool(_coerce_optional_bool(value))
            continue
        if value is None:
            normalized[key] = None
            continue
        text = str(value).strip()
        normalized[key] = text or None
    return normalized


def _extract_json_payload(path: Path, kind: str) -> Any:
    if kind == "jsonl":
        with path.open("r", encoding="utf-8") as fh:
            for line in fh:
                line = line.strip()
                if not line:
                    continue
                return json.loads(line)
        return {}
    with path.open("r", encoding="utf-8") as fh:
        return json.load(fh)


def _extract_json_metadata(path: Path, kind: str) -> Dict[str, Any]:
    payload = _extract_json_payload(path, kind)
    stubbed: bool | None = None
    authentic: bool | None = None
    provenance: Dict[str, Any] = {}
    requires: set[str] = set()

    def _ingest(obj: Mapping[str, Any]) -> None:
        nonlocal stubbed, authentic
        if stubbed is None:
            stubbed = _coerce_optional_bool(obj.get("stubbed"))
        if authentic is None:
            authentic = _coerce_optional_bool(obj.get("authentic"))
        prov = obj.get("provenance")
        if isinstance(prov, Mapping):
            for key, value in prov.items():
                provenance.setdefault(str(key), value)
        auth_block = obj.get("authenticity")
        if isinstance(auth_block, Mapping):
            if stubbed is None:
                stubbed = _coerce_optional_bool(auth_block.get("stubbed"))
            if authentic is None:
                authentic = _coerce_optional_bool(auth_block.get("authentic"))
            prov_auth = auth_block.get("provenance")
            if isinstance(prov_auth, Mapping):
                for key, value in prov_auth.items():
                    provenance.setdefault(str(key), value)
            for item in _iterable_strings(auth_block.get("requires")):
                requires.add(item)
        for key in ("run_id", "code_sha", "env_tag", "condition_id"):
            if key in obj and obj[key] is not None:
                provenance.setdefault(key, obj[key])
        for nested_key in ("metadata", "meta", "extra", "details"):
            nested = obj.get(nested_key)
            if isinstance(nested, Mapping):
                _ingest(nested)

    if isinstance(payload, Mapping):
        _ingest(payload)
    elif isinstance(payload, list):
        for entry in payload:
            if isinstance(entry, Mapping):
                _ingest(entry)
                if provenance:
                    break

    return {
        "available": True,
        "raw": payload if isinstance(payload, Mapping) else None,
        "provenance": provenance,
        "stubbed": stubbed,
        "authentic": authentic,
        "extra": {},
        "requires": sorted(requires),
    }


def _extract_parquet_metadata(path: Path) -> Dict[str, Any]:
    if pq is None:  # pragma: no cover - executed when pyarrow missing
        return {
            "available": False,
            "raw": None,
            "provenance": {},
            "stubbed": None,
            "authentic": None,
            "extra": {},
            "requires": [],
        }

    metadata = pq.read_metadata(path).metadata or {}
    decoded = _decode_metadata(metadata)
    extra: Dict[str, Any] = {}

    def _ingest_meta_blob(blob: str, *, label: str) -> None:
        try:
            payload = json.loads(blob)
        except Exception:
            extra.setdefault(f"{label}_error", blob)
            return
        if isinstance(payload, Mapping):
            for key, value in payload.items():
                if key == "provenance" and isinstance(value, Mapping):
                    existing = extra.setdefault("provenance", {})
                    if isinstance(existing, dict):
                        for prov_key, prov_val in value.items():
                            existing.setdefault(str(prov_key), prov_val)
                else:
                    extra.setdefault(str(key), value)

    if "wg_meta" in decoded:
        _ingest_meta_blob(decoded["wg_meta"], label="wg_meta")
    if "waveguide.meta" in decoded:
        _ingest_meta_blob(decoded["waveguide.meta"], label="waveguide_meta")
    for key, value in list(decoded.items()):
        if key.startswith("wg_meta_"):
            extra.setdefault(key[len("wg_meta_"):], value)

    stubbed = _coerce_optional_bool(extra.get("stubbed"))
    authentic = _coerce_optional_bool(extra.get("authentic"))
    if stubbed is None:
        stubbed = _coerce_optional_bool(decoded.get("waveguide.stubbed"))
    if authentic is None:
        authentic = _coerce_optional_bool(decoded.get("waveguide.authentic"))
    if stubbed is None:
        stubbed = _coerce_optional_bool(decoded.get("stubbed"))
    if authentic is None:
        authentic = _coerce_optional_bool(decoded.get("authentic"))

    provenance: Dict[str, Any] = {}
    for key in ("run_id", "code_sha", "env_tag", "condition_id", "strict"):
        if key in decoded:
            provenance[key] = decoded[key]

    prov_extra = extra.get("provenance")
    if isinstance(prov_extra, Mapping):
        for key, value in prov_extra.items():
            provenance.setdefault(str(key), value)

    auth_block = extra.get("authenticity")
    if isinstance(auth_block, Mapping):
        if stubbed is None:
            stubbed = _coerce_optional_bool(auth_block.get("stubbed"))
        if authentic is None:
            authentic = _coerce_optional_bool(auth_block.get("authentic"))
        prov_auth = auth_block.get("provenance")
        if isinstance(prov_auth, Mapping):
            for key, value in prov_auth.items():
                provenance.setdefault(str(key), value)
        for item in _iterable_strings(auth_block.get("requires")):
            extra.setdefault("requires", [])
            if isinstance(extra["requires"], list):
                if item not in extra["requires"]:
                    extra["requires"].append(item)

    requires: List[str] = []
    if isinstance(extra.get("requires"), list):
        requires = [str(item) for item in extra["requires"] if item]

    return {
        "available": True,
        "raw": decoded,
        "provenance": provenance,
        "stubbed": stubbed,
        "authentic": authentic,
        "extra": extra,
        "requires": sorted(set(requires)),
    }


def _extract_csv_metadata(path: Path) -> Dict[str, Any]:
    footer_blob: str | None = None
    try:
        with path.open("rb") as fh:
            fh.seek(0, 2)
            size = fh.tell()
            fh.seek(max(size - 4096, 0))
            tail = fh.read().decode(errors="ignore")
    except FileNotFoundError:
        raise
    except Exception:
        tail = ""
    for line in reversed(tail.splitlines()):
        stripped = line.strip()
        if stripped.startswith("# waveguide.auth="):
            footer_blob = stripped.split("=", 1)[1].strip()
            break

    extra: Dict[str, Any] = {}
    provenance: Dict[str, Any] = {}
    stubbed: bool | None = None
    authentic: bool | None = None
    if footer_blob:
        try:
            payload = json.loads(footer_blob)
        except Exception:
            extra["waveguide_auth_error"] = footer_blob
        else:
            if isinstance(payload, Mapping):
                extra.update(payload)
                prov = payload.get("provenance")
                if isinstance(prov, Mapping):
                    provenance = {str(k): v for k, v in prov.items()}
                stubbed = _coerce_optional_bool(payload.get("stubbed"))
                authentic = _coerce_optional_bool(payload.get("authentic"))

    return {
        "available": True,
        "raw": footer_blob,
        "provenance": provenance,
        "stubbed": stubbed,
        "authentic": authentic,
        "extra": extra,
        "requires": [],
    }


def _extract_s2p_metadata(path: Path) -> Dict[str, Any]:
    provenance: Dict[str, Any] = {}
    stubbed: bool | None = None
    authentic: bool | None = None
    extra: Dict[str, Any] = {}
    try:
        with path.open("r", encoding="utf-8", errors="ignore") as fh:
            for _ in range(50):
                position = fh.tell()
                line = fh.readline()
                if not line or not line.lstrip().startswith("!"):
                    fh.seek(position)
                    break
                stripped = line.strip()
                if "waveguide-authentic:" in stripped:
                    authentic = _coerce_optional_bool(stripped.split(":", 1)[1])
                elif "waveguide-stubbed:" in stripped:
                    stubbed = _coerce_optional_bool(stripped.split(":", 1)[1])
                elif "waveguide-provenance:" in stripped:
                    blob = stripped.split(":", 1)[1].strip()
                    try:
                        prov = json.loads(blob)
                    except Exception:
                        extra["waveguide_provenance_error"] = blob
                    else:
                        if isinstance(prov, Mapping):
                            provenance = {str(k): v for k, v in prov.items()}
    except FileNotFoundError:
        raise

    return {
        "available": True,
        "raw": None,
        "provenance": provenance,
        "stubbed": stubbed,
        "authentic": authentic,
        "extra": extra,
        "requires": [],
    }


def _check_auth(
    *,
    path: Path,
    provenance: Mapping[str, Any],
    stubbed: bool | None,
    authentic: bool | None,
    require_authentic: bool,
    available: bool,
) -> None:
    if stubbed is True:
        raise RuntimeError(f"Authenticity gate failed for {path}: artifact marked stubbed")
    if authentic is False:
        raise RuntimeError(f"Authenticity gate failed for {path}: authenticity flag false")
    if require_authentic:
        if not available:
            raise RuntimeError(
                f"Authenticity gate failed for {path}: parquet metadata unavailable (pyarrow missing)"
            )
        if authentic is not True:
            raise RuntimeError(
                f"Authenticity gate failed for {path}: authenticity metadata missing or indeterminate"
            )
        missing = [
            key
            for key in ("run_id", "code_sha", "env_tag")
            if not provenance.get(key)
        ]
        if missing:
            raise RuntimeError(
                f"Authenticity gate failed for {path}: missing provenance fields {missing}"
            )


def prepare_metadata(path: str | Path, *, require_authentic: bool = False) -> Dict[str, Any]:
    """Inspect ``path`` and return provenance/authenticity metadata."""

    target = Path(path)
    if not target.exists():
        raise FileNotFoundError(f"Artifact not found: {target}")

    suffix = target.suffix.lower()
    name_lower = target.name.lower()
    if suffix == ".parquet":
        meta = _extract_parquet_metadata(target)
        kind = "parquet"
    elif suffix == ".json":
        meta = _extract_json_metadata(target, "json")
        kind = "json"
    elif name_lower.endswith(".jsonl"):
        meta = _extract_json_metadata(target, "jsonl")
        kind = "jsonl"
    elif suffix == ".csv":
        meta = _extract_csv_metadata(target)
        kind = "csv"
    elif suffix == ".s2p":
        meta = _extract_s2p_metadata(target)
        kind = "s2p"
    else:
        raise RuntimeError(f"Unsupported artifact format for authenticity scan: {target}")

    provenance = _normalize_provenance(meta.get("provenance", {}))
    code_hash = _norm_code_hash(provenance.get("code_sha"))
    provenance["code_sha"] = code_hash

    stubbed = _coerce_optional_bool(meta.get("stubbed"))
    authentic = _coerce_optional_bool(meta.get("authentic"))
    _check_auth(
        path=target,
        provenance=provenance,
        stubbed=stubbed,
        authentic=authentic,
        require_authentic=require_authentic,
        available=bool(meta.get("available", True)),
    )

    return {
        "path": str(target),
        "format": kind,
        "provenance": provenance,
        "code_sha": provenance.get("code_sha"),
        "stubbed": stubbed,
        "authentic": authentic,
        "requires": meta.get("requires", []),
        "metadata": meta.get("raw"),
        "extra": meta.get("extra", {}),
        "available": bool(meta.get("available", True)),
    }


def scan_artifacts(paths: Iterable[str | Path], *, require_authentic: bool = True) -> List[Dict[str, Any]]:
    """Return metadata for all ``paths``; fail fast on stubbed/malformed artifacts."""

    results: List[Dict[str, Any]] = []
    for raw_path in paths:
        if not raw_path:
            continue
        meta = prepare_metadata(raw_path, require_authentic=require_authentic)
        if meta.get("authentic") is not True:
            raise RuntimeError(f"Authenticity metadata missing for {meta['path']}")
        results.append(meta)
    return results


__all__ = ["prepare_metadata", "scan_artifacts"]
