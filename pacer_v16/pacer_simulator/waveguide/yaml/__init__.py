"""Minimal YAML loader/dumper used when PyYAML is unavailable.

This module intentionally provides a *very* small subset of PyYAML's
``safe_load``/``safe_dump`` API that is sufficient for the configuration
files used throughout the Waveguide repository.  The goal is not to be a
complete YAML implementation but rather a pragmatic fallback so that the
CLI tooling keeps working in environments where PyYAML has not been
installed.

The parser understands the constructs that appear in the repo's configs:

* mappings with string keys
* nested mappings with indentation based structure
* sequences introduced by ``-``
* inline mappings ``{ key: value }`` and sequences ``[a, b]``
* scalars: strings, integers, floats (including scientific notation),
  booleans (true/false), and null (~/null)

Anything outside of this subset will raise :class:`YAMLError` so we fail
fast rather than silently producing incorrect data.  Should the config
surface new YAML features we can extend this shim accordingly.
"""

from __future__ import annotations

import ast
import copy
from dataclasses import dataclass
import json
import math
import re
from typing import Any, List

__all__ = [
    "YAMLError",
    "safe_load",
    "load",
    "safe_dump",
    "dump",
]


class YAMLError(RuntimeError):
    """Raised when the lightweight parser encounters unsupported syntax."""


def safe_load(stream: Any) -> Any:
    """Parse ``stream`` into Python objects.

    ``stream`` may be a text string, ``bytes`` or a file-like object.  The
    returned objects are composed of ``dict``/``list``/scalars just like
    PyYAML's :func:`safe_load` would provide for the supported subset.
    """

    if hasattr(stream, "read"):
        text = stream.read()
    else:
        text = stream
    if isinstance(text, bytes):
        text = text.decode("utf-8")
    if not isinstance(text, str):
        raise TypeError("safe_load expects str, bytes or a text stream")
    parser = _YamlParser(text)
    return parser.parse()


load = safe_load


def safe_dump(data: Any, stream: Any | None = None, *, sort_keys: bool = True) -> str | None:
    """Serialize ``data`` into YAML.

    Only the subset produced by :func:`safe_load` is supported.  When
    ``stream`` is provided the YAML is written to it and ``None`` is
    returned.  Otherwise the YAML string is returned.  ``sort_keys``
    mirrors the PyYAML option of the same name.
    """

    emitter = _YamlEmitter(sort_keys=sort_keys)
    rendered = emitter.render(data)
    if stream is None:
        return rendered
    stream.write(rendered)
    if not rendered.endswith("\n"):
        stream.write("\n")
    return None


dump = safe_dump


_BOOL_MAP = {"true": True, "false": False}
_NULL_VALUES = {"null": None, "~": None}


def _strip_comment(text: str) -> str:
    in_single = False
    in_double = False
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "#" and not in_single and not in_double:
            return text[:idx]
    return text


def _split_key_value(text: str) -> tuple[str, str | None]:
    in_single = False
    in_double = False
    brace_depth = 0
    bracket_depth = 0
    for idx, ch in enumerate(text):
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "{" and not in_single and not in_double:
            brace_depth += 1
        elif ch == "}" and not in_single and not in_double and brace_depth:
            brace_depth -= 1
        elif ch == "[" and not in_single and not in_double:
            bracket_depth += 1
        elif ch == "]" and not in_single and not in_double and bracket_depth:
            bracket_depth -= 1
        elif (
            ch == ":"
            and not in_single
            and not in_double
            and brace_depth == 0
            and bracket_depth == 0
        ):
            key = text[:idx].strip()
            value = text[idx + 1 :].strip()
            return key, value
    return text.strip(), None


def _split_top_level(text: str, sep: str) -> List[str]:
    parts: List[str] = []
    buf: List[str] = []
    in_single = False
    in_double = False
    brace_depth = 0
    bracket_depth = 0
    for ch in text:
        if ch == "'" and not in_double:
            in_single = not in_single
        elif ch == '"' and not in_single:
            in_double = not in_double
        elif ch == "{" and not in_single and not in_double:
            brace_depth += 1
        elif ch == "}" and not in_single and not in_double and brace_depth:
            brace_depth -= 1
        elif ch == "[" and not in_single and not in_double:
            bracket_depth += 1
        elif ch == "]" and not in_single and not in_double and bracket_depth:
            bracket_depth -= 1
        if (
            ch == sep
            and not in_single
            and not in_double
            and brace_depth == 0
            and bracket_depth == 0
        ):
            parts.append("".join(buf).strip())
            buf = []
        else:
            buf.append(ch)
    tail = "".join(buf).strip()
    if tail:
        parts.append(tail)
    return parts


def _parse_scalar(token: str) -> Any:
    lowered = token.lower()
    if lowered in _BOOL_MAP:
        return _BOOL_MAP[lowered]
    if lowered in _NULL_VALUES:
        return None
    if token.startswith("'") or token.startswith('"'):
        try:
            return ast.literal_eval(token)
        except (ValueError, SyntaxError) as exc:  # pragma: no cover - safety net
            raise YAMLError(str(exc))
    if re.fullmatch(r"[-+]?[0-9]+", token):
        try:
            return int(token)
        except ValueError as exc:  # pragma: no cover - safety net
            raise YAMLError(str(exc))
    if re.fullmatch(r"[-+]?[0-9]*\.[0-9]+([eE][-+]?[0-9]+)?", token) or re.fullmatch(
        r"[-+]?[0-9]+[eE][-+]?[0-9]+", token
    ):
        try:
            return float(token)
        except ValueError as exc:  # pragma: no cover - safety net
            raise YAMLError(str(exc))
    return token


def _parse_inline_mapping(text: str) -> dict[str, Any]:
    assert text.startswith("{") and text.endswith("}"), text
    inner = text[1:-1].strip()
    if not inner:
        return {}
    result: dict[str, Any] = {}
    for item in _split_top_level(inner, ","):
        if not item:
            continue
        key, value = _split_key_value(item)
        if value is None:
            raise YAMLError(f"Inline mapping entry missing value: {item!r}")
        result[key] = _parse_value(value)
    return result


def _parse_inline_sequence(text: str) -> list[Any]:
    assert text.startswith("[") and text.endswith("]"), text
    inner = text[1:-1].strip()
    if not inner:
        return []
    return [_parse_value(part) for part in _split_top_level(inner, ",")]


def _parse_value(token: str) -> Any:
    if token.startswith("{") and token.endswith("}"):
        return _parse_inline_mapping(token)
    if token.startswith("[") and token.endswith("]"):
        return _parse_inline_sequence(token)
    return _parse_scalar(token)


@dataclass
class _Line:
    indent: int
    content: str


class _YamlParser:
    def __init__(self, text: str):
        self.lines: List[_Line] = self._preprocess(text)
        self.anchors: dict[str, Any] = {}

    def _preprocess(self, text: str) -> List[_Line]:
        processed: List[_Line] = []
        for raw in text.splitlines():
            stripped = raw.rstrip()
            if not stripped:
                continue
            indent = len(stripped) - len(stripped.lstrip(" "))
            content = stripped.lstrip()
            if not content or content.startswith("#"):
                continue
            content = _strip_comment(content).strip()
            if not content or content == "---" or content == "...":
                continue
            processed.append(_Line(indent=indent, content=content))
        return processed

    def parse(self) -> Any:
        if not self.lines:
            return None
        value, next_index = self._parse_block(0, self.lines[0].indent)
        if next_index != len(self.lines):
            raise YAMLError("Unexpected trailing content in YAML stream")
        return value

    def _parse_block(self, index: int, indent: int) -> tuple[Any, int]:
        if index >= len(self.lines):
            return None, index
        line = self.lines[index]
        if line.indent < indent:
            return None, index
        if line.indent > indent:
            raise YAMLError("Unexpected indentation")
        if line.content.startswith("- ") or line.content == "-":
            return self._parse_sequence(index, indent)
        return self._parse_mapping(index, indent)

    def _parse_sequence(self, index: int, indent: int) -> tuple[list[Any], int]:
        result: list[Any] = []
        while index < len(self.lines):
            line = self.lines[index]
            if line.indent != indent or (not line.content.startswith("- ") and line.content != "-"):
                break
            remainder = line.content[1:].strip()
            index += 1
            if not remainder:
                item, index = self._consume_nested(index, indent)
            else:
                item, index = self._parse_sequence_item(remainder, index, indent)
            result.append(item)
        return result, index

    def _parse_sequence_item(self, token: str, index: int, indent: int) -> tuple[Any, int]:
        key, inline_value = _split_key_value(token)
        if inline_value is None or key == token:
            value = _parse_value(token)
            value, index = self._maybe_merge_into(value, index, indent)
            return value, index
        # Treat ``- key: value`` as a mapping entry within this sequence item.
        item: dict[str, Any] = {}
        if inline_value:
            item[key] = _parse_value(inline_value)
        else:
            nested, index = self._consume_nested(index, indent)
            item[key] = nested
            return item, index
        index = self._maybe_extend_mapping(item, index, indent)
        return item, index

    def _maybe_merge_into(self, value: Any, index: int, indent: int) -> tuple[Any, int]:
        if index >= len(self.lines):
            return value, index
        next_line = self.lines[index]
        if next_line.indent <= indent:
            return value, index
        nested, index = self._parse_block(index, next_line.indent)
        if value is None:
            value = nested
        elif isinstance(value, dict) and isinstance(nested, dict):
            value.update(nested)
        else:
            raise YAMLError("Sequence item cannot be followed by nested block")
        return value, index

    def _maybe_extend_mapping(self, item: dict[str, Any], index: int, indent: int) -> int:
        if index >= len(self.lines):
            return index
        next_line = self.lines[index]
        if next_line.indent <= indent:
            return index
        nested, index = self._parse_block(index, next_line.indent)
        if nested is None:
            return index
        if isinstance(nested, dict):
            item.update(nested)
            return index
        raise YAMLError("Expected mapping entries for sequence item")

    def _consume_nested(self, index: int, indent: int) -> tuple[Any, int]:
        if index >= len(self.lines):
            return None, index
        next_line = self.lines[index]
        if next_line.indent <= indent:
            return None, index
        return self._parse_block(index, next_line.indent)

    def _parse_mapping(self, index: int, indent: int) -> tuple[dict[str, Any], int]:
        result: dict[str, Any] = {}
        while index < len(self.lines):
            line = self.lines[index]
            if line.indent != indent or line.content.startswith("- ") or line.content == "-":
                break
            key, value_part = _split_key_value(line.content)
            if not key:
                raise YAMLError("Mapping key cannot be empty")
            anchor_name: str | None = None
            if value_part is not None and value_part.startswith("&"):
                anchor_bits = value_part.split(None, 1)
                anchor_name = anchor_bits[0][1:]
                value_part = anchor_bits[1] if len(anchor_bits) > 1 else ""
            index += 1
            if value_part is None:
                nested, index = self._consume_nested(index, indent)
                value = nested if nested is not None else {}
                if anchor_name:
                    self._register_anchor(anchor_name, value)
                if key == "<<":
                    self._merge_into_mapping(result, value)
                    continue
                result[key] = value
                continue
            if value_part == "":
                nested, index = self._consume_nested(index, indent)
                value = nested if nested is not None else {}
                if anchor_name:
                    self._register_anchor(anchor_name, value)
                if key == "<<":
                    self._merge_into_mapping(result, value)
                    continue
                result[key] = value
                continue
            if value_part.startswith("*"):
                value = self._resolve_alias(value_part[1:])
            else:
                value = _parse_value(value_part)
            if isinstance(value, dict):
                index = self._maybe_extend_mapping(value, index, indent)
            else:
                index = self._maybe_merge_scalar_followup(index, indent)
            if anchor_name:
                self._register_anchor(anchor_name, value)
            if key == "<<":
                self._merge_into_mapping(result, value)
                continue
            result[key] = value
        return result, index

    def _maybe_merge_scalar_followup(self, index: int, indent: int) -> int:
        if index >= len(self.lines):
            return index
        next_line = self.lines[index]
        if next_line.indent <= indent:
            return index
        raise YAMLError("Scalar value cannot be followed by nested block")

    def _register_anchor(self, name: str, value: Any) -> None:
        if not name:
            raise YAMLError("Anchor name cannot be empty")
        self.anchors[name] = copy.deepcopy(value)

    def _resolve_alias(self, name: str) -> Any:
        if not name:
            raise YAMLError("Alias name cannot be empty")
        if name not in self.anchors:
            raise YAMLError(f"Unknown alias {name!r}")
        return copy.deepcopy(self.anchors[name])

    def _merge_into_mapping(self, target: dict[str, Any], value: Any) -> None:
        if value is None:
            return
        if isinstance(value, dict):
            target.update(value)
            return
        if isinstance(value, list):
            for item in value:
                if not isinstance(item, dict):
                    raise YAMLError("Merge list entries must be mappings")
                target.update(item)
            return
        raise YAMLError("Merge value must be a mapping or list of mappings")


class _YamlEmitter:
    def __init__(self, *, sort_keys: bool):
        self.sort_keys = sort_keys

    def render(self, data: Any) -> str:
        lines = self._render_value(data, indent=0)
        rendered = "\n".join(lines)
        if not rendered.endswith("\n"):
            rendered += "\n"
        return rendered

    def _render_value(self, value: Any, *, indent: int) -> List[str]:
        if isinstance(value, dict):
            return self._render_mapping(value, indent=indent)
        if isinstance(value, list):
            return self._render_sequence(value, indent=indent)
        return [" " * indent + self._format_scalar(value)]

    def _render_mapping(self, mapping: dict[str, Any], *, indent: int) -> List[str]:
        if not mapping:
            return [" " * indent + "{}"]
        items = mapping.items()
        if self.sort_keys:
            items = sorted(items)
        lines: List[str] = []
        for key, value in items:
            key_str = str(key)
            if isinstance(value, dict):
                if value:
                    lines.append(" " * indent + f"{key_str}:")
                    lines.extend(self._render_value(value, indent=indent + 2))
                else:
                    lines.append(" " * indent + f"{key_str}: {{}}")
                continue
            if isinstance(value, list):
                if value:
                    lines.append(" " * indent + f"{key_str}:")
                    lines.extend(self._render_value(value, indent=indent + 2))
                else:
                    lines.append(" " * indent + f"{key_str}: []")
                continue
            scalar_line = self._format_scalar(value)
            lines.append(" " * indent + f"{key_str}: {scalar_line}")
        return lines

    def _render_sequence(self, sequence: list[Any], *, indent: int) -> List[str]:
        if not sequence:
            return [" " * indent + "[]"]
        lines: List[str] = []
        for item in sequence:
            if isinstance(item, dict):
                if item:
                    lines.append(" " * indent + "-")
                    lines.extend(self._render_value(item, indent=indent + 2))
                else:
                    lines.append(" " * indent + "- {}")
                continue
            if isinstance(item, list):
                if item:
                    lines.append(" " * indent + "-")
                    lines.extend(self._render_value(item, indent=indent + 2))
                else:
                    lines.append(" " * indent + "- []")
                continue
            lines.append(" " * indent + f"- {self._format_scalar(item)}")
        return lines

    def _format_scalar(self, value: Any) -> str:
        if isinstance(value, bool):
            return "true" if value else "false"
        if value is None:
            return "null"
        if isinstance(value, (int,)):
            return str(value)
        if isinstance(value, float):
            if math.isnan(value) or math.isinf(value):
                raise YAMLError("Cannot represent NaN or infinite floats in YAML")
            return format(value, ".15g")
        if isinstance(value, str):
            if value == "":
                return "''"
            if _needs_quotes(value):
                return json.dumps(value)
            return value
        raise YAMLError(f"Unsupported scalar type: {type(value)!r}")


_SAFE_UNQUOTED_RE = re.compile(r"^[A-Za-z0-9_./-]+$")


def _needs_quotes(value: str) -> bool:
    if value.strip() != value:
        return True
    lowered = value.lower()
    if lowered in _BOOL_MAP or lowered in _NULL_VALUES:
        return True
    if re.fullmatch(r"[-+]?[0-9]+", value) or re.fullmatch(
        r"[-+]?[0-9]*\.[0-9]+([eE][-+]?[0-9]+)?", value
    ) or re.fullmatch(r"[-+]?[0-9]+[eE][-+]?[0-9]+", value):
        return True
    return _SAFE_UNQUOTED_RE.fullmatch(value) is None
