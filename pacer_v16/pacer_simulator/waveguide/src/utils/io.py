# """IO helpers with graceful fallbacks when optional dependencies are absent."""
from __future__ import annotations

import json
import os
import platform
import uuid
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import (
    Any,
    Dict,
    Iterable,
    List,
    Mapping,
    Optional,
    Sequence,
    Tuple,
    Union,
)

from .authentic import scan_artifacts  # re-export for CLI helpers
from .logging import log
from .mode import is_strict, thread_env_snapshot  # type: ignore
from .provenance import register_artifact, register_config_path

# ----------------------------- Optional dependencies -----------------------------
try:  # Optional heavy deps
    import pyarrow as pa  # type: ignore
    import pyarrow.parquet as pq  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    pa = None  # type: ignore
    pq = None  # type: ignore

try:  # Optional heavy deps
    import pandas as pd  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    pd = None  # type: ignore

try:  # Optional schema validator
    from jsonschema import Draft202012Validator  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    Draft202012Validator = None  # type: ignore

try:  # Optional YAML dependency
    import yaml  # type: ignore
except ModuleNotFoundError:  # pragma: no cover - exercised in minimal envs
    yaml = None  # type: ignore

_HAVE_PARQUET = pa is not None and pq is not None and pd is not None

_AUTH_VERSION = "wg4.0"

# Keep the repository-root lookup first so CLIs remain usable when launched
# from a different working directory (for example, a scheduler work dir),
# while retaining the relative paths used by lightweight callers and tests.
_REPO_ROOT = Path(__file__).resolve().parents[2]
_SCHEMA_SEARCH_ROOTS = [
    _REPO_ROOT / "contracts" / "schema",
    _REPO_ROOT / "schemas",
    Path("contracts") / "schema",
    Path("schemas"),
]


def _normalize_timestamp(value: Any) -> str:
    """Return a UTC ISO-8601 timestamp (with ``Z`` suffix)."""

    if isinstance(value, str):
        candidate = value.strip()
        if candidate:
            # Accept already-normalized strings.
            if candidate.endswith("Z") or candidate.endswith("z"):
                return candidate[:-1] + "Z"
            try:
                dt = datetime.fromisoformat(candidate.replace("Z", "+00:00"))
            except ValueError:
                return candidate
            return (
                dt.astimezone(timezone.utc)
                .replace(tzinfo=timezone.utc)
                .isoformat()
                .replace("+00:00", "Z")
            )
    if isinstance(value, datetime):
        dt = value.astimezone(timezone.utc)
        return dt.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")
    now = datetime.now(timezone.utc)
    return now.replace(tzinfo=timezone.utc).isoformat().replace("+00:00", "Z")


def _normalize_missing_deps(values: Any) -> List[str]:
    if values is None:
        return []
    if isinstance(values, (str, bytes)):
        text = values.decode("utf-8", errors="ignore") if isinstance(values, bytes) else values
        return [text] if text else []
    if isinstance(values, Sequence):
        cleaned = {str(item) for item in values if item not in (None, "")}
        return sorted(cleaned)
    return []


def _normalize_units(units: Mapping[str, Any] | str) -> Dict[str, str] | str:
    if isinstance(units, Mapping):
        normalized: Dict[str, str] = {}
        for key, value in units.items():
            if key is None:
                continue
            key_str = str(key).strip()
            if not key_str:
                continue
            if value is None:
                continue
            value_str = str(value).strip()
            if not value_str:
                continue
            normalized[key_str] = value_str
        rates_units = normalized.get("rates")
        if rates_units is not None and rates_units != "Hz":
            raise ValueError(f"Waveguide rates must be Hz; got units['rates']={rates_units!r}")
        return normalized

    units_str = str(units).strip()
    if units_str != "Hz":
        raise ValueError(f"Waveguide is Hz-only; got units={units_str!r}")
    return "Hz"


# =============================================================================
# Metadata helpers
# =============================================================================
@dataclass(slots=True)
class MetadataBundle:
    """Structured metadata payload for parquet/JSON writers."""

    metadata: Dict[str, Any]
    authenticity: Dict[str, Any]


def prepare_metadata(
    *,
    run_id: str,
    code_sha: str,
    env_tag: str,
    generated_at_utc: str | None = None,
    units: Mapping[str, Any] | str = "Hz",
    require_authentic: bool = False,
    stubbed: bool | None = None,
    extra_authenticity: Mapping[str, Any] | None = None,
    producer: str | None = None,
    fallback_reason: str | None = None,
    missing_deps: Sequence[str] | None = None,
) -> MetadataBundle:
    """
    Return canonical provenance/authenticity bundles for artifact writers.

    - Writers are stubbed by default in this codebase; pass require_authentic=True
      to flip to authentic-only and enforce flags.
    """
    normalized_units = _normalize_units(units)

    generated_stamp = _normalize_timestamp(generated_at_utc)

    provenance: Dict[str, Any] = {
        "run_id": str(run_id),
        "code_sha": str(code_sha or "dev"),
        "env_tag": str(env_tag or "waveguide"),
    }
    provenance.setdefault("generated_at_utc", generated_stamp)
    if isinstance(normalized_units, dict):
        provenance["units"] = dict(normalized_units)
    else:
        provenance["units"] = normalized_units
    if require_authentic:
        provenance["require_authentic"] = True

    authenticity: Dict[str, Any] = dict(extra_authenticity or {})
    if isinstance(normalized_units, dict):
        authenticity["units"] = dict(normalized_units)
    else:
        authenticity["units"] = normalized_units

    stub_flag: Optional[bool]
    if stubbed is not None:
        stub_flag = bool(stubbed)
    else:
        stub_flag = _coerce_bool(authenticity.get("stubbed"))
        if stub_flag is None:
            stub_flag = False

    if require_authentic and stub_flag:
        raise ValueError("Cannot mark artifact as authentic when stubbed=True")

    authenticity["stubbed"] = bool(stub_flag)
    authenticity["authentic"] = not bool(stub_flag)
    authenticity.setdefault("version", _AUTH_VERSION)
    authenticity.setdefault("producer", str(producer or authenticity.get("producer") or "unknown"))
    authenticity["generated_at_utc"] = _normalize_timestamp(
        authenticity.get("generated_at_utc") or generated_stamp
    )

    if fallback_reason is not None:
        reason = str(fallback_reason).strip()
        if reason:
            authenticity["fallback_reason"] = reason
        else:
            authenticity.pop("fallback_reason", None)

    if missing_deps is not None:
        deps = _normalize_missing_deps(missing_deps)
        if deps:
            authenticity["missing_deps"] = deps
        else:
            authenticity.pop("missing_deps", None)
    elif "missing_deps" in authenticity:
        authenticity["missing_deps"] = _normalize_missing_deps(authenticity.get("missing_deps"))

    return MetadataBundle(metadata=provenance, authenticity=authenticity)


# =============================================================================
# Internal normalization utilities
# =============================================================================
def _as_rows(obj: Any) -> List[Dict[str, Any]]:
    """Normalize ``obj`` into a list of dictionaries."""
    if _HAVE_PARQUET and isinstance(obj, pa.Table):  # pragma: no cover - requires pyarrow
        obj = obj.to_pandas()
    if pd is not None and isinstance(obj, pd.DataFrame):
        return obj.to_dict(orient="records")
    if isinstance(obj, dict):
        return [dict(obj)]
    if isinstance(obj, Sequence):
        return [dict(row) for row in obj]
    raise TypeError(
        "write_parquet fallback expects dict, list[dict], pandas DataFrame, or pa.Table"
    )


def _prepare_shard_rows(rows: List[Dict[str, Any]]) -> None:
    env = thread_env_snapshot()
    for row in rows:
        row.setdefault("host", platform.node())
        row.setdefault("pid", int(os.getpid()))
        row.setdefault("omp_threads", str(env.get("OMP_NUM_THREADS", "")))
        row.setdefault("mkl_threads", str(env.get("MKL_NUM_THREADS", "")))
        row.setdefault("openblas_threads", str(env.get("OPENBLAS_NUM_THREADS", "")))


def _coerce_bool(value: Any) -> Optional[bool]:
    if value is None:
        return None
    if isinstance(value, bool):
        return value
    if isinstance(value, (int, float)):
        return bool(value)
    if isinstance(value, str):
        lowered = value.strip().lower()
        if lowered in {"true", "1", "yes", "on"}:
            return True
        if lowered in {"false", "0", "no", "off"}:
            return False
        return None
    return None


def _normalize_code_sha(value: Any) -> Optional[str]:
    if value is None:
        return None
    code = str(value).strip()
    if not code:
        return None
    if code.startswith(("0x", "0X")):
        code = code[2:]
    return code.lower()


def _extract_units(data: Mapping[str, Any]) -> Optional[Any]:
    units = data.get("units")
    if units not in (None, ""):
        return units
    for key in ("authenticity", "provenance", "metadata", "wg_meta"):
        nested = data.get(key)
        if isinstance(nested, Mapping):
            nested_units = _extract_units(nested)
            if nested_units not in (None, ""):
                return nested_units
    return None


def _extract_code_sha(data: Mapping[str, Any]) -> Optional[str]:
    for key in ("code_sha", "code_hash"):
        if key in data:
            normalized = _normalize_code_sha(data.get(key))
            if normalized:
                return normalized
    for key in ("authenticity", "provenance", "metadata", "wg_meta"):
        nested = data.get(key)
        if isinstance(nested, Mapping):
            nested_code = _extract_code_sha(nested)
            if nested_code:
                return nested_code
    return None


def _extract_auth_flags(data: Mapping[str, Any]) -> Tuple[Optional[bool], Optional[bool]]:
    stubbed = _coerce_bool(data.get("stubbed"))
    authentic = _coerce_bool(data.get("authentic"))
    auth_block = data.get("authenticity")
    if isinstance(auth_block, Mapping):
        if stubbed is None:
            stubbed = _coerce_bool(auth_block.get("stubbed"))
        if authentic is None:
            authentic = _coerce_bool(auth_block.get("authentic"))
    return stubbed, authentic


def _normalize_meta_extra(
    meta_extra: Dict[str, Any] | None,
    *,
    require_authentic: bool,
) -> Dict[str, Any] | None:
    """Return a copy of ``meta_extra`` with authenticity flags normalized."""
    extras = dict(meta_extra or {})
    authenticity = extras.pop("authenticity", None)
    stubbed_flag = extras.pop("stubbed", None)
    authentic_flag = extras.pop("authentic", None)

    if authenticity is not None and not isinstance(authenticity, Mapping):
        if isinstance(authenticity, str):
            try:
                authenticity = json.loads(authenticity)
            except Exception:
                authenticity = {"raw": authenticity}
        else:
            authenticity = {"raw": authenticity}

    auth_dict: Dict[str, Any] = {}
    if isinstance(authenticity, Mapping):
        auth_dict = {str(k): authenticity[k] for k in authenticity}

    if stubbed_flag is not None:
        auth_dict["stubbed"] = bool(stubbed_flag)
    if authentic_flag is not None:
        auth_dict["authentic"] = bool(authentic_flag)

    if not auth_dict and require_authentic:
        auth_dict = {"stubbed": False, "authentic": True}

    if auth_dict:
        auth_dict["stubbed"] = bool(auth_dict.get("stubbed", False))
        auth_dict["authentic"] = bool(auth_dict.get("authentic", not auth_dict["stubbed"]))
        if require_authentic and (auth_dict["stubbed"] or not auth_dict["authentic"]):
            raise ValueError(
                "require_authentic=True but metadata indicates a stubbed or unauthentic artifact"
            )
        extras["authenticity"] = auth_dict
        extras.setdefault("stubbed", auth_dict["stubbed"])
        extras.setdefault("authentic", auth_dict["authentic"])
    elif require_authentic:
        extras["authenticity"] = {"stubbed": False, "authentic": True}
        extras.setdefault("stubbed", False)
        extras.setdefault("authentic", True)

    return extras or None


def _build_metadata(
    schema_name: str,
    metadata: Dict[str, Any],
    meta_extra: Dict[str, Any] | None,
) -> Tuple[Dict[str, Any], Dict[str, Any] | None]:
    """Merge/normalize writer metadata; return (base_meta, normalized_extra)."""
    base_meta: Dict[str, Any] = {"schema_name": schema_name}
    provided = dict(metadata or {})
    base_meta.update(provided)

    # Default: writers are stubbed unless flipped by caller/auth helper
    if "stubbed" in base_meta:
        coerced = _coerce_bool(base_meta.get("stubbed"))
        if coerced is not None:
            base_meta["stubbed"] = coerced
    else:
        base_meta["stubbed"] = True

    if "authentic" in base_meta:
        coerced = _coerce_bool(base_meta.get("authentic"))
        if coerced is not None:
            base_meta["authentic"] = coerced
    else:
        base_meta["authentic"] = False

    schema_versions = {
        "gap_sweep.schema.json": "gap_sweep@1.1.0",
        "shard.schema.json": "shard@1.0.0",
        "qec_raw.schema.json": "qec_raw@1.0.0",
        "qec_shots.schema.json": "qec_shots@1.0.0",
        "transient_spectroscopy.schema.json": "transient_spectroscopy@1.1.0",
        "survival.schema.json": "survival@1.0.0",
        "qec_is.schema.json": "qec_is@1.0.0",
    }
    try:
        key = schema_name if schema_name.endswith(".json") else f"{schema_name}.schema.json"
        base_meta.setdefault("schema_version", schema_versions.get(key, key))
    except Exception as exc:  # pragma: no cover - defensive
        log("io_schema_version_error", schema=schema_name, error=repr(exc))

    normalized_extra = _normalize_meta_extra(
        meta_extra, require_authentic=bool(provided.get("require_authentic", False))
    )

    # Threads & environment snapshot; strict mode enforces single-thread gates
    try:
        threads = thread_env_snapshot()
        base_meta.setdefault("threads", threads)
        import sys as _sys

        base_meta.setdefault("py_version", _sys.version.split()[0])
        for mod in ("numpy", "scipy", "pandas", "stim", "pymatching"):
            try:
                _m = __import__(mod)
                base_meta.setdefault(f"ver_{mod}", getattr(_m, "__version__", "?"))
            except Exception:
                continue
        if is_strict():
            for key in (
                "OMP_NUM_THREADS",
                "MKL_NUM_THREADS",
                "OPENBLAS_NUM_THREADS",
                "NUMEXPR_NUM_THREADS",
            ):
                if str(threads.get(key, "")) not in ("1", ""):
                    raise ValueError(
                        f"Strict threads gate failed: {key}={threads.get(key)} (expected 1)"
                    )
    except Exception as exc:
        if is_strict():
            raise
        log("io_thread_snapshot_failed", error=repr(exc))

    # Stash normalized_extra in a compact JSON blob if serializable
    if normalized_extra is not None:
        try:
            base_meta.setdefault("wg_meta", json.dumps(normalized_extra))
        except Exception:
            for k, v in normalized_extra.items():
                base_meta[f"wg_meta_{k}"] = v

    # Let extra flags/units/code hash flow into top-level if not explicitly provided
    if normalized_extra is not None and isinstance(normalized_extra, Mapping):
        stubbed_extra, authentic_extra = _extract_auth_flags(normalized_extra)
        if "stubbed" not in provided and stubbed_extra is not None:
            base_meta["stubbed"] = bool(stubbed_extra)
        if "authentic" not in provided and authentic_extra is not None:
            base_meta["authentic"] = bool(authentic_extra)
        if "units" not in base_meta:
            units_extra = _extract_units(normalized_extra)
            if units_extra not in (None, ""):
                base_meta["units"] = units_extra
        extra_code = _extract_code_sha(normalized_extra)
        if extra_code and not _normalize_code_sha(base_meta.get("code_sha")):
            base_meta["code_sha"] = extra_code
        if extra_code and "code_hash" in base_meta:
            base_meta["code_hash"] = extra_code

    # Normalize code hash fields
    code_sha_norm = _normalize_code_sha(base_meta.get("code_sha"))
    if code_sha_norm:
        base_meta["code_sha"] = code_sha_norm
    code_hash_norm = _normalize_code_sha(base_meta.get("code_hash"))
    if code_hash_norm:
        base_meta["code_hash"] = code_hash_norm
        base_meta.setdefault("code_sha", code_hash_norm)

    return base_meta, normalized_extra


# =============================================================================
# Parquet writer/reader
# =============================================================================
def write_parquet(
    df: Union["pd.DataFrame", "pa.Table", Sequence[Dict[str, Any]], Dict[str, Any]],
    path: str,
    schema_name: str,
    metadata: Dict[str, Any],
    *,
    validate: bool = True,
    meta_extra: Dict[str, Any] | None = None,
    require_authentic: bool = False,
    authenticity: Mapping[str, Any] | None = None,
) -> str:
    """Persist ``df`` to ``path`` embedding provenance metadata."""
    meta_primary = dict(metadata or {})
    if require_authentic:
        meta_primary.setdefault("require_authentic", True)

    # Normalize extra & build metadata
    normalized_meta_extra = _normalize_meta_extra(meta_extra, require_authentic=require_authentic)
    auth_block: Dict[str, Any] | None = None
    if authenticity is not None:
        auth_block = {str(k): authenticity[k] for k in authenticity}
    elif normalized_meta_extra and isinstance(normalized_meta_extra, Mapping):
        candidate = normalized_meta_extra.get("authenticity")
        if isinstance(candidate, Mapping):
            auth_block = {str(k): candidate[k] for k in candidate}
        elif {"stubbed", "authentic", "version", "producer"}.intersection(
            normalized_meta_extra.keys()
        ):
            auth_block = {str(k): normalized_meta_extra[k] for k in normalized_meta_extra}
    base_meta, normalized_extra = _build_metadata(schema_name, meta_primary, normalized_meta_extra)

    if auth_block is not None:
        try:
            base_meta["authenticity"] = json.dumps(auth_block)
        except Exception:
            base_meta["authenticity"] = json.dumps({str(k): str(v) for k, v in auth_block.items()})
        # ``authenticity`` is a first-class input to this writer.  Propagate
        # its flags to the top-level metadata before constructing the
        # ``waveguide.*`` compatibility fields below.  Previously callers
        # could provide ``authentic={True, stubbed=False}`` in the bundle
        # while the writer still emitted its default ``stubbed=true`` flags.
        # That produced contradictory provenance for otherwise identical
        # artifacts (notably PACER histogram shards).
        if "stubbed" in auth_block:
            base_meta["stubbed"] = bool(auth_block["stubbed"])
        if "authentic" in auth_block:
            base_meta["authentic"] = bool(auth_block["authentic"])

    # Additional require_authentic guards
    if require_authentic:
        code_sha = _normalize_code_sha(base_meta.get("code_sha")) or _normalize_code_sha(
            base_meta.get("code_hash")
        )
        if not code_sha:
            raise ValueError(
                "write_parquet(require_authentic=True) requires a code hash "
                "(code_sha/code_hash) in metadata"
            )
        base_meta["code_sha"] = code_sha
        if "code_hash" in base_meta:
            base_meta["code_hash"] = code_sha
        units_val = base_meta.get("units")
        if units_val in (None, ""):
            raise ValueError("write_parquet(require_authentic=True) requires 'units' metadata")
        # Force flags
        base_meta["stubbed"] = False
        base_meta["authentic"] = True
        if normalized_extra is not None and isinstance(normalized_extra, Mapping):
            normalized_extra = dict(normalized_extra)
            normalized_extra["stubbed"] = False
            normalized_extra["authentic"] = True
            try:
                base_meta["wg_meta"] = json.dumps(normalized_extra)
            except Exception:
                for k, v in normalized_extra.items():
                    base_meta[f"wg_meta_{k}"] = v

    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)

    if _HAVE_PARQUET:
        df_pd = df.to_pandas() if (pa is not None and isinstance(df, pa.Table)) else df  # type: ignore[arg-type]
        if not isinstance(df_pd, pd.DataFrame):
            if isinstance(df_pd, dict):
                df_pd = pd.DataFrame([df_pd])
            elif isinstance(df_pd, Sequence):
                df_pd = pd.DataFrame(list(df_pd))
            else:
                raise TypeError(
                    "write_parquet expected a pandas DataFrame-compatible input "
                    "when pyarrow is available"
                )
        if schema_name.endswith("shard.schema.json"):
            rows = df_pd.to_dict(orient="records")
            _prepare_shard_rows(rows)
            df_pd = pd.DataFrame(rows)
        table = pa.Table.from_pandas(df_pd)
        meta_bytes: Dict[bytes, bytes] = {
            str(k).encode("utf-8"): str(v).encode("utf-8") for k, v in base_meta.items()
        }
        authkit_meta: Dict[str, Any] = {
            "authentic": bool(base_meta.get("authentic", False)),
            "stubbed": bool(base_meta.get("stubbed", True)),
            "provenance": {},
        }
        provenance = authkit_meta["provenance"]
        for key in (
            "run_id",
            "code_sha",
            "code_hash",
            "env_tag",
            "schema_name",
            "schema_version",
            "producer",
            "created_utc",
        ):
            value = base_meta.get(key)
            if value not in (None, ""):
                provenance[str(key)] = value
        if isinstance(normalized_extra, Mapping):
            extra_prov = normalized_extra.get("provenance")
            if isinstance(extra_prov, Mapping):
                for key, value in extra_prov.items():
                    if value in (None, ""):
                        continue
                    provenance.setdefault(str(key), value)
        meta_bytes[b"waveguide.meta"] = json.dumps(authkit_meta, separators=(",", ":")).encode(
            "utf-8"
        )
        meta_bytes[b"waveguide.authentic"] = json.dumps(authkit_meta["authentic"]).encode("utf-8")
        meta_bytes[b"waveguide.stubbed"] = json.dumps(authkit_meta["stubbed"]).encode("utf-8")
        table = table.replace_schema_metadata(meta_bytes)
        tmp_path = f"{path}.tmp.{uuid.uuid4().hex}"
        pq.write_table(table, tmp_path, compression="zstd")
        os.replace(tmp_path, path)
        if validate and pd is not None:
            try:
                # Pandas 3.x may materialize nullable string values as NaN.
                # JSON schemas distinguish null from NaN, so validate a
                # JSON-compatible object view while retaining the original
                # frame for Parquet serialization.
                validation_frame = df_pd.astype(object).where(pd.notna(df_pd), None)
                report = validate_schema(validation_frame, schema_name)
                if not report.get("validated", False):
                    raise ValueError(f"Schema validation failed for {path}: {report.get('errors')}")
            except FileNotFoundError:
                if is_strict():
                    raise
        register_artifact(path, kind="parquet")
        return path

    # Fallback (no pyarrow/pandas): write compact JSON payload
    rows = _as_rows(df)
    if schema_name.endswith("shard.schema.json"):
        _prepare_shard_rows(rows)
    payload = {"schema_name": schema_name, "metadata": base_meta, "rows": rows}
    tmp_path = f"{path}.tmp.{uuid.uuid4().hex}"
    with open(tmp_path, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp_path, path)
    if validate:
        try:
            report = validate_schema(rows, schema_name)
            if is_strict() and not report.get("validated", False):
                raise ValueError(f"Schema validation failed for {path}: {report.get('errors')}")
        except FileNotFoundError:
            if is_strict():
                raise
    register_artifact(path, kind="parquet")
    return path


def read_parquet(path: str, schema_name: str | None = None) -> Any:
    """
    Return table-like data from ``path``.

    When pandas/pyarrow are unavailable this falls back to returning a list of
    dictionaries corresponding to the stored rows.
    """
    if _HAVE_PARQUET:
        table = pq.read_table(path)
        df = table.to_pandas()
        df.attrs["file_metadata"] = table.schema.metadata or {}
        return df

    with open(path, "r", encoding="utf-8-sig") as fh:
        payload = json.load(fh)
    rows = payload.get("rows", [])
    if pd is not None:
        df = pd.DataFrame(rows)
        if schema_name:
            df.attrs.setdefault("schema_name", schema_name)
        return df
    return rows


# =============================================================================
# JSON writer (atomic), with authenticity normalization
# =============================================================================
def _normalize_json_payload(obj: Any, *, require_authentic: bool) -> Any:
    """Return a JSON-serializable object with normalized authenticity metadata."""
    if not isinstance(obj, Mapping):
        if require_authentic:
            raise TypeError("require_authentic JSON writes expect a mapping payload")
        return obj

    payload: Dict[str, Any] = dict(obj)
    authenticity = payload.get("authenticity")

    if authenticity is not None and not isinstance(authenticity, Mapping):
        if isinstance(authenticity, str):
            try:
                authenticity = json.loads(authenticity)
            except Exception as exc:  # pragma: no cover - defensive
                raise TypeError("authenticity metadata must be JSON-decodable") from exc
        else:
            raise TypeError("authenticity metadata must be a mapping")

    auth_dict: Dict[str, Any] = {}
    if isinstance(authenticity, Mapping):
        auth_dict = {str(k): authenticity[k] for k in authenticity}

    if not auth_dict and require_authentic:
        auth_dict = {"stubbed": False, "authentic": True}

    if auth_dict:
        auth_dict["stubbed"] = bool(auth_dict.get("stubbed", False))
        auth_dict["authentic"] = bool(auth_dict.get("authentic", not auth_dict["stubbed"]))
        if require_authentic and (auth_dict["stubbed"] or not auth_dict["authentic"]):
            raise ValueError(
                "require_authentic=True but authenticity metadata indicates a stubbed artifact"
            )
        payload["authenticity"] = auth_dict
    elif require_authentic:
        payload["authenticity"] = {"stubbed": False, "authentic": True}

    if require_authentic:
        # Enforce presence of code hash + units for authentic JSON artifacts
        code_sha = _extract_code_sha(payload)
        if not code_sha:
            raise ValueError(
                "write_json(require_authentic=True) requires a code hash in the payload"
            )
        payload.setdefault("code_sha", code_sha)
        if "code_hash" in payload:
            payload["code_hash"] = code_sha
        units_val = payload.get("units") or _extract_units(payload)
        if units_val in (None, ""):
            raise ValueError(
                "write_json(require_authentic=True) requires units metadata in the payload"
            )
        payload.setdefault("units", units_val)

    return payload


def write_json(
    obj: Any,
    path: str,
    *,
    metadata: Mapping[str, Any] | None = None,
    authenticity: Mapping[str, Any] | None = None,
    require_authentic: bool = False,
    validate: bool | str | None = None,
    schema: str | None = None,
    schema_name: str | None = None,
    meta_extra: Mapping[str, Any] | None = None,
) -> str:
    """Write JSON atomically with minimal whitespace; return ``path``."""
    dirpath = os.path.dirname(path)
    if dirpath:
        os.makedirs(dirpath, exist_ok=True)
    tmp = f"{path}.tmp.{uuid.uuid4().hex}"
    normalized_meta_extra = _normalize_meta_extra(
        dict(meta_extra) if meta_extra is not None else None,
        require_authentic=require_authentic,
    )
    metadata_payload: Dict[str, Any] | None = dict(metadata) if metadata is not None else None
    if normalized_meta_extra:
        extra_meta = {
            k: normalized_meta_extra[k]
            for k in normalized_meta_extra
            if k not in ("authenticity", "stubbed", "authentic")
        }
        if extra_meta:
            metadata_payload = metadata_payload or {}
            metadata_payload.update(extra_meta)
        if authenticity is None:
            candidate = normalized_meta_extra.get("authenticity")
            if candidate is not None:
                authenticity = dict(candidate)
    payload = _normalize_json_payload(obj, require_authentic=False)
    if metadata_payload is not None:
        payload = dict(payload)
        payload.setdefault("provenance", metadata_payload)
    if authenticity is not None:
        payload = dict(payload)
        payload.setdefault("authenticity", dict(authenticity))
    payload = _normalize_json_payload(payload, require_authentic=require_authentic)
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(payload, fh, separators=(",", ":"))
    os.replace(tmp, path)

    if validate:
        schema_name_final: str | None
        if isinstance(validate, str):
            schema_name_final = validate
        elif isinstance(schema_name, str):
            schema_name_final = schema_name
        elif isinstance(schema, str):
            schema_name_final = schema
        else:
            schema_name_final = None
        if schema_name_final:
            validate_schema(payload, schema_name_final)
    register_artifact(path, kind="json")
    return path


# =============================================================================
# JSON schema validation
# =============================================================================
def _schema_path(schema_name: str) -> str:
    if os.path.exists(schema_name):
        return schema_name

    def _candidate_paths(name: str) -> Iterable[Path]:
        for root in _SCHEMA_SEARCH_ROOTS:
            yield root / name

    for candidate in _candidate_paths(schema_name):
        if candidate.exists():
            return str(candidate)

    if not schema_name.endswith(".json"):
        for suffix in (".json", ".schema.json"):
            for candidate in _candidate_paths(f"{schema_name}{suffix}"):
                if candidate.exists():
                    return str(candidate)

    raise FileNotFoundError(f"Schema not found for name: {schema_name}")


def validate_schema(data: Any, schema_name: str) -> Dict[str, Any]:
    """Validate ``data`` against JSON schema when jsonschema is available."""
    if Draft202012Validator is None:  # pragma: no cover - exercised in minimal envs
        return {"validated": False, "errors": ["jsonschema unavailable"]}

    path = _schema_path(schema_name)
    with open(path, "r", encoding="utf-8-sig") as fh:
        schema = json.load(fh)
    validator = Draft202012Validator(schema)

    def _jsonify_row(row: Dict[str, Any]) -> Dict[str, Any]:
        out: Dict[str, Any] = {}
        for k, v in row.items():
            if isinstance(v, (list, tuple)):
                out[k] = v
                continue
            missing_value = False
            if pd is not None:
                try:
                    missing = pd.isna(v)
                    missing_value = (
                        isinstance(missing, bool) or missing.__class__.__name__ == "bool_"
                    ) and bool(missing)
                except Exception:
                    missing_value = False
            if missing_value:
                out[k] = None
                continue
            if hasattr(v, "tolist"):
                try:
                    out[k] = v.tolist()
                    continue
                except Exception:
                    pass
            out[k] = v
        return out

    def _iter_rows(obj: Any) -> Iterable[Dict[str, Any]]:
        if pd is not None and isinstance(obj, pd.DataFrame):
            for row in obj.to_dict(orient="records"):
                if isinstance(row, dict):
                    yield _jsonify_row(row)
        elif pa is not None and isinstance(obj, pa.Table):  # pragma: no cover - requires pyarrow
            for row in obj.to_pandas().to_dict(orient="records"):
                if isinstance(row, dict):
                    yield _jsonify_row(row)
        elif isinstance(obj, Sequence):
            for row in obj:
                if isinstance(row, dict):
                    yield _jsonify_row(row)
        elif isinstance(obj, dict):
            yield _jsonify_row(obj)
        else:
            raise TypeError("Unsupported data type for schema validation")

    errors: List[Dict[str, Any]] = []
    count = 0
    for idx, row in enumerate(_iter_rows(data)):
        count += 1
        for err in validator.iter_errors(row):
            if len(errors) < 20:
                errors.append({"index": idx, "path": list(err.path), "message": err.message})
    return {"validated": len(errors) == 0, "errors": errors, "count": count}


__all__ = [
    "MetadataBundle",
    "prepare_metadata",
    "write_parquet",
    "read_parquet",
    "write_json",
    "scan_artifacts",
    "validate_schema",
    "read_yaml",
]


def read_yaml(path: str | os.PathLike[str]) -> Dict[str, Any]:
    """Return the YAML payload at *path* as a dictionary.

    This helper centralizes YAML ingestion so CLIs share the same optional
    dependency guard. When PyYAML is unavailable we raise a ``RuntimeError``
    mirroring the other optional dependency behaviours in this module.
    """

    if yaml is None:  # pragma: no cover - exercised when PyYAML missing
        raise RuntimeError("PyYAML is required to read configuration files")
    register_config_path(path)
    try:
        with open(path, "r", encoding="utf-8") as fh:
            data = yaml.safe_load(fh) or {}
    except FileNotFoundError:
        raise
    except Exception as exc:  # pragma: no cover - depends on yaml internals
        raise RuntimeError(f"Failed to parse YAML config {path!s}: {exc}") from exc
    if not isinstance(data, dict):
        raise TypeError("YAML configuration must decode to a mapping")
    return {str(k): data[k] for k in data}
