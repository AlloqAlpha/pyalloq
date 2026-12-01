"""Static AST safety verification and structural novelty similarity for evolved code."""

from __future__ import annotations

import ast
from collections.abc import Iterable
from dataclasses import dataclass

DEFAULT_ALLOWED_IMPORTS: frozenset[str] = frozenset(
    {"numpy", "pandas", "scipy", "math", "statistics", "pyalloq_core"}
)

DEFAULT_FORBIDDEN_CALLS: frozenset[str] = frozenset(
    {
        "__import__",
        "breakpoint",
        "compile",
        "delattr",
        "dir",
        "eval",
        "exec",
        "getattr",
        "globals",
        "input",
        "locals",
        "memoryview",
        "open",
        "setattr",
        "type",
        "vars",
    }
)

DEFAULT_FORBIDDEN_DUNDERS: frozenset[str] = frozenset(
    {
        "__bases__",
        "__builtins__",
        "__class__",
        "__closure__",
        "__code__",
        "__dict__",
        "__func__",
        "__globals__",
        "__import__",
        "__loader__",
        "__mro__",
        "__self__",
        "__spec__",
        "__subclasses__",
    }
)


@dataclass(frozen=True, slots=True)
class ASTSafetyReport:
    """Validation result returned by :class:`ASTSafetyValidator`."""

    is_safe: bool
    violations: tuple[str, ...]
    node_count: int
    max_depth: int
    imported_modules: tuple[str, ...] = ()


class ASTSafetyValidator:
    """Pre-execution static AST safety gate blocking unsafe imports, builtins & escapes."""

    def __init__(
        self,
        *,
        allowed_imports: Iterable[str] = DEFAULT_ALLOWED_IMPORTS,
        forbidden_calls: Iterable[str] = DEFAULT_FORBIDDEN_CALLS,
        max_nodes: int = 500,
        max_depth: int = 24,
    ) -> None:
        self.allowed_imports = frozenset(allowed_imports)
        self.forbidden_calls = frozenset(forbidden_calls)
        self.max_nodes = max(20, int(max_nodes))
        self.max_depth = max(2, int(max_depth))

    def validate(
        self,
        source: str,
        *,
        required_function: str | None = None,
    ) -> ASTSafetyReport:
        """Inspect ``source`` AST without executing code; return :class:`ASTSafetyReport`."""
        try:
            tree = ast.parse(source, mode="exec")
        except SyntaxError as exc:
            return ASTSafetyReport(
                is_safe=False,
                violations=(f"syntax_error: {exc.msg} (line {exc.lineno})",),
                node_count=0,
                max_depth=0,
            )

        violations: list[str] = []
        imports_found: list[str] = []
        node_count = 0
        observed_depth = 0
        defined_funcs: set[str] = set()

        def _visit(node: ast.AST, depth: int) -> None:
            nonlocal node_count, observed_depth
            node_count += 1
            observed_depth = max(observed_depth, depth)

            if isinstance(node, ast.FunctionDef):
                defined_funcs.add(node.name)
            elif isinstance(node, ast.AsyncFunctionDef):
                violations.append("async_def_forbidden")
            elif isinstance(node, ast.Import):
                for alias in node.names:
                    root = alias.name.split(".", 1)[0]
                    imports_found.append(alias.name)
                    if root not in self.allowed_imports:
                        violations.append(f"forbidden_import:{alias.name}")
            elif isinstance(node, ast.ImportFrom):
                mod = node.module or ""
                root = mod.split(".", 1)[0]
                if node.level > 0:
                    violations.append(f"relative_import_forbidden:{mod}")
                if mod:
                    imports_found.append(mod)
                if root not in self.allowed_imports:
                    violations.append(f"forbidden_import:{mod or '<empty>'}")
                for alias in node.names:
                    if alias.name == "*":
                        violations.append(f"wildcard_import_forbidden:{mod}")
            elif isinstance(node, ast.Call):
                if (
                    isinstance(node.func, ast.Name)
                    and node.func.id in self.forbidden_calls
                ):
                    violations.append(f"forbidden_call:{node.func.id}")
                elif (
                    isinstance(node.func, ast.Attribute)
                    and node.func.attr in self.forbidden_calls
                ):
                    violations.append(f"forbidden_call:{node.func.attr}")
            elif isinstance(node, ast.Attribute):
                if node.attr in DEFAULT_FORBIDDEN_DUNDERS or (
                    node.attr.startswith("__") and node.attr.endswith("__")
                ):
                    violations.append(f"forbidden_dunder_attr:{node.attr}")
            elif isinstance(node, ast.Name) and node.id in DEFAULT_FORBIDDEN_DUNDERS:
                violations.append(f"forbidden_name:{node.id}")

            for child in ast.iter_child_nodes(node):
                _visit(child, depth + 1)

        _visit(tree, 0)

        if node_count > self.max_nodes:
            violations.append(f"ast_node_limit_exceeded({node_count}>{self.max_nodes})")
        if observed_depth > self.max_depth:
            violations.append(
                f"ast_depth_limit_exceeded({observed_depth}>{self.max_depth})"
            )
        if required_function is not None and required_function not in defined_funcs:
            violations.append(f"missing_required_function:{required_function}")

        deduped = tuple(dict.fromkeys(violations))
        return ASTSafetyReport(
            is_safe=(len(deduped) == 0),
            violations=deduped,
            node_count=node_count,
            max_depth=observed_depth,
            imported_modules=tuple(dict.fromkeys(imports_found)),
        )


def _normalize_ast_shingles(source: str) -> set[tuple[str, ...]]:
    """Extract structure-only parent->child AST type shingles (ignoring identifiers/literals)."""
    try:
        tree = ast.parse(source, mode="exec")
    except SyntaxError:
        return set()
    shingles: set[tuple[str, ...]] = set()
    for node in ast.walk(tree):
        children = tuple(type(c).__name__ for c in ast.iter_child_nodes(node))
        shingles.add((type(node).__name__, *children))
    return shingles


def ast_structural_similarity(source_a: str, source_b: str) -> float:
    """Compute structural AST Jaccard similarity in ``[0, 1]`` for novelty gating."""
    if source_a.strip() == source_b.strip():
        return 1.0
    sa = _normalize_ast_shingles(source_a)
    sb = _normalize_ast_shingles(source_b)
    if not sa and not sb:
        return 1.0
    if not sa or not sb:
        return 0.0
    return float(len(sa & sb)) / float(len(sa | sb))


__all__ = [
    "DEFAULT_ALLOWED_IMPORTS",
    "DEFAULT_FORBIDDEN_CALLS",
    "DEFAULT_FORBIDDEN_DUNDERS",
    "ASTSafetyReport",
    "ASTSafetyValidator",
    "ast_structural_similarity",
]
