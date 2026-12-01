"""Provider-safe JSON schema flattening and validation helpers."""

from __future__ import annotations

import copy
import hashlib
import json
from typing import Any

from pydantic import BaseModel


def _dereference_node(
    node: Any,
    defs: dict[str, Any],
    *,
    visiting: frozenset[str],
    strict_objects: bool,
    flatten_nullable: bool,
) -> Any:
    if isinstance(node, list):
        return [
            _dereference_node(
                item,
                defs,
                visiting=visiting,
                strict_objects=strict_objects,
                flatten_nullable=flatten_nullable,
            )
            for item in node
        ]
    if not isinstance(node, dict):
        return node

    if "$ref" in node:
        ref = str(node["$ref"])
        prefix = "#/$defs/"
        if not ref.startswith(prefix):
            raise ValueError(f"Unsupported external/non-local JSON schema $ref: {ref}")
        def_name = ref[len(prefix) :]
        if def_name in visiting:
            raise ValueError(f"Recursive JSON schema $ref detected for '{def_name}'.")
        if def_name not in defs:
            raise ValueError(f"Missing $defs entry for $ref: {ref}")
        resolved = copy.deepcopy(defs[def_name])
        # Preserve outer sibling description/title if present
        for meta_key in ("description", "title", "default"):
            if meta_key in node and meta_key not in resolved:
                resolved[meta_key] = node[meta_key]
        return _dereference_node(
            resolved,
            defs,
            visiting=visiting | {def_name},
            strict_objects=strict_objects,
            flatten_nullable=flatten_nullable,
        )

    out: dict[str, Any] = {}
    for k, v in node.items():
        if k == "$defs":
            continue
        out[k] = _dereference_node(
            v,
            defs,
            visiting=visiting,
            strict_objects=strict_objects,
            flatten_nullable=flatten_nullable,
        )

    # Optionally simplify Pydantic's `anyOf: [T, {"type": "null"}]` for stricter backends
    if flatten_nullable and "anyOf" in out and isinstance(out["anyOf"], list):
        non_null = [
            branch
            for branch in out["anyOf"]
            if not (isinstance(branch, dict) and branch.get("type") == "null")
        ]
        has_null = len(non_null) < len(out["anyOf"])
        if len(non_null) == 1 and isinstance(non_null[0], dict):
            merged = dict(non_null[0])
            for mk in ("description", "title", "default"):
                if mk in out and mk not in merged:
                    merged[mk] = out[mk]
            if has_null:
                merged["nullable"] = True
            out = merged

    if strict_objects and out.get("type") == "object":
        out["additionalProperties"] = False
        props = out.get("properties")
        if isinstance(props, dict):
            out["required"] = list(props.keys())

    return out


def to_provider_json_schema(
    model_cls: type[BaseModel],
    *,
    strict_objects: bool = True,
    flatten_nullable: bool = False,
) -> dict[str, Any]:
    """Export a ``$ref``-free, ``$defs``-free JSON schema safe for LLM providers."""
    raw = model_cls.model_json_schema()
    defs = raw.get("$defs", {})
    if not isinstance(defs, dict):
        defs = {}
    inlined = _dereference_node(
        raw,
        defs,
        visiting=frozenset(),
        strict_objects=strict_objects,
        flatten_nullable=flatten_nullable,
    )
    if not isinstance(inlined, dict):
        raise TypeError("Top-level JSON schema must be an object.")
    return inlined


def _walk_check(node: Any, path: str = "$") -> None:
    if isinstance(node, list):
        for idx, item in enumerate(node):
            _walk_check(item, f"{path}[{idx}]")
        return
    if not isinstance(node, dict):
        return
    if "$ref" in node or "$defs" in node:
        raise ValueError(f"Residual $ref/$defs found at {path}.")
    if "patternProperties" in node:
        raise ValueError(f"Unsupported patternProperties found at {path}.")
    for key, val in node.items():
        _walk_check(val, f"{path}.{key}")


def assert_provider_safe_schema(model_cls: type[BaseModel]) -> dict[str, Any]:
    """Validate that ``model_cls`` produces a provider-safe ``$ref``-free schema."""
    schema = to_provider_json_schema(model_cls, strict_objects=True)
    _walk_check(schema)
    if schema.get("type") != "object":
        raise ValueError(f"{model_cls.__name__} top-level schema must be 'object'.")
    return schema


def schema_hash(model_cls: type[BaseModel]) -> str:
    """Return a deterministic SHA-256 hash of ``model_cls``'s provider JSON schema."""
    schema = to_provider_json_schema(model_cls, strict_objects=True)
    payload = json.dumps(schema, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(payload.encode("utf-8")).hexdigest()


__all__ = [
    "assert_provider_safe_schema",
    "schema_hash",
    "to_provider_json_schema",
]
