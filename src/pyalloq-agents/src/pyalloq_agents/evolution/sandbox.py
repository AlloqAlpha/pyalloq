"""Isolated code execution sandboxes (SubprocessSandbox + optional DockerSandbox)."""

from __future__ import annotations

import json
import os
import subprocess
import sys
import tempfile
import time
from abc import ABC, abstractmethod
from collections.abc import Mapping
from dataclasses import dataclass
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

from pyalloq_agents.evolution.ast_guard import (
    DEFAULT_ALLOWED_IMPORTS,
    ASTSafetyValidator,
)

_ISOLATED_RUNNER = """
import builtins
import json
import math
import statistics
import sys
from pathlib import Path
from typing import Any, cast

import numpy as np
import pandas as pd

ALLOWED = frozenset(json.loads(sys.argv[1]))
WORK_DIR = Path(sys.argv[2])
SOURCE_FILE = WORK_DIR / "candidate.py"
INPUTS_FILE = WORK_DIR / "inputs.npz"
META_FILE = WORK_DIR / "meta.json"
OUT_FILE = WORK_DIR / "output.json"

_real_import = builtins.__import__


def _safe_import(name, globals=None, locals=None, fromlist=(), level=0):
    if level and level > 0:
        raise ImportError("Relative imports are disabled inside sandbox.")
    root = str(name).split(".", 1)[0]
    if root not in ALLOWED:
        raise ImportError(f"Import '{name}' is blocked inside sandbox.")
    return _real_import(name, globals, locals, fromlist, level)


SAFE_BUILTINS = {
    "abs": builtins.abs,
    "all": builtins.all,
    "any": builtins.any,
    "bool": builtins.bool,
    "dict": builtins.dict,
    "enumerate": builtins.enumerate,
    "float": builtins.float,
    "int": builtins.int,
    "isinstance": builtins.isinstance,
    "len": builtins.len,
    "list": builtins.list,
    "max": builtins.max,
    "min": builtins.min,
    "pow": builtins.pow,
    "range": builtins.range,
    "round": builtins.round,
    "set": builtins.set,
    "sorted": builtins.sorted,
    "str": builtins.str,
    "sum": builtins.sum,
    "tuple": builtins.tuple,
    "zip": builtins.zip,
    "ValueError": builtins.ValueError,
    "TypeError": builtins.TypeError,
    "ZeroDivisionError": builtins.ZeroDivisionError,
    "__import__": _safe_import,
}


def main():
    meta = json.loads(META_FILE.read_text(encoding="utf-8"))
    assets = list(meta["assets"])
    dates = pd.to_datetime(meta["dates"], format="ISO8601", utc=True)
    mode = meta["mode"]

    with np.load(INPUTS_FILE) as npz:
        prices = pd.DataFrame(npz["prices"], index=dates, columns=assets)
        features = {}
        for k in meta.get("feature_keys", []):
            features[k] = pd.DataFrame(npz[f"feat_{k}"], index=dates, columns=assets)
        cov = pd.DataFrame(npz["cov"], index=assets, columns=assets) if "cov" in npz else None
        mu = pd.Series(npz["mu"], index=assets) if "mu" in npz else None

    source = SOURCE_FILE.read_text(encoding="utf-8")
    ns = {"__builtins__": SAFE_BUILTINS, "np": np, "pd": pd, "math": math, "statistics": statistics}
    compiled = compile(source, "<evolved_candidate>", "exec")
    exec(compiled, ns, ns)

    if mode == "alpha":
        fn = ns.get("compute_alpha")
        if not callable(fn):
            raise RuntimeError("Missing callable compute_alpha(prices, features).")
        raw = fn(prices, features)
    elif mode == "weights":
        fn = ns.get("compute_weights")
        if not callable(fn):
            raise RuntimeError("Missing callable compute_weights(prices, cov, mu, features).")
        raw = fn(prices, cov, mu, features)
    else:
        raise RuntimeError(f"Unknown sandbox mode: {mode}")

    if isinstance(raw, pd.Series):
        arr = raw.reindex(assets).to_numpy(dtype=np.float64)
    else:
        arr = np.asarray(raw, dtype=np.float64).reshape(-1)

    if len(arr) != len(assets):
        raise ValueError(f"Expected vector of length {len(assets)}, got {len(arr)}.")
    if not np.all(np.isfinite(arr)):
        raise ValueError("Candidate returned NaN or Inf values.")

    OUT_FILE.write_text(
        json.dumps({"values": [float(v) for v in arr]}), encoding="utf-8"
    )


if __name__ == "__main__":
    main()
"""


@dataclass(frozen=True, slots=True)
class SandboxExecutionResult:
    """Validated result emitted by a sandbox execution."""

    ok: bool
    values: np.ndarray | None = None
    error: str = ""
    elapsed_seconds: float = 0.0
    timed_out: bool = False
    memory_exceeded: bool = False


class BaseCodeSandbox(ABC):
    """Abstract sandbox interface for isolated alpha and weight code evaluation."""

    def __init__(self, *, ast_validator: ASTSafetyValidator | None = None) -> None:
        self.ast_validator = ast_validator or ASTSafetyValidator()

    @abstractmethod
    def execute_alpha(
        self,
        source: str,
        prices: pd.DataFrame,
        features: Mapping[str, pd.DataFrame] | None = None,
    ) -> SandboxExecutionResult:
        """Execute ``compute_alpha(prices, features)`` inside the sandbox."""

    @abstractmethod
    def execute_weights(
        self,
        source: str,
        prices: pd.DataFrame,
        cov: pd.DataFrame,
        mu: pd.Series,
        features: Mapping[str, pd.DataFrame] | None = None,
    ) -> SandboxExecutionResult:
        """Execute ``compute_weights(prices, cov, mu, features)`` inside the sandbox."""


class SubprocessSandbox(BaseCodeSandbox):
    """OS-isolated subprocess sandbox (scrubbed env, `-I`, resource caps, `.npz` IPC)."""

    def __init__(
        self,
        *,
        timeout_seconds: float = 5.0,
        max_memory_mb: int = 512,
        max_cpu_seconds: int = 4,
        ast_validator: ASTSafetyValidator | None = None,
    ) -> None:
        super().__init__(ast_validator=ast_validator)
        self.timeout_seconds = max(0.2, float(timeout_seconds))
        self.max_memory_mb = max(64, int(max_memory_mb))
        self.max_cpu_seconds = max(1, int(max_cpu_seconds))

    def _run_isolated(
        self,
        *,
        mode: str,
        required_fn: str,
        source: str,
        prices: pd.DataFrame,
        features: Mapping[str, pd.DataFrame] | None = None,
        cov: pd.DataFrame | None = None,
        mu: pd.Series | None = None,
    ) -> SandboxExecutionResult:
        t0 = time.perf_counter()
        report = self.ast_validator.validate(source, required_function=required_fn)
        if not report.is_safe:
            return SandboxExecutionResult(
                ok=False,
                error=f"AST validation failed: {', '.join(report.violations)}",
                elapsed_seconds=time.perf_counter() - t0,
            )

        assets = [str(c) for c in prices.columns]
        dates = [
            pd.Timestamp(ts).tz_localize("UTC").isoformat()
            if pd.Timestamp(ts).tzinfo is None
            else pd.Timestamp(ts).tz_convert("UTC").isoformat()
            for ts in prices.index
        ]

        arrays: dict[str, np.ndarray] = {
            "prices": prices.to_numpy(dtype=np.float64),
        }
        feat_keys: list[str] = []
        if features:
            for k, df in features.items():
                if isinstance(df, pd.DataFrame):
                    aligned = df.reindex(index=prices.index, columns=assets).fillna(0.0)
                    arrays[f"feat_{k}"] = aligned.to_numpy(dtype=np.float64)
                    feat_keys.append(str(k))
        if cov is not None:
            arrays["cov"] = (
                cov.reindex(index=assets, columns=assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        if mu is not None:
            arrays["mu"] = mu.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)

        with tempfile.TemporaryDirectory(prefix="pyalloq_evo_") as tmp_str:
            work_dir = Path(tmp_str)
            (work_dir / "candidate.py").write_text(source, encoding="utf-8")
            (work_dir / "_runner.py").write_text(_ISOLATED_RUNNER, encoding="utf-8")
            cast(Any, np.savez)(work_dir / "inputs.npz", **arrays)
            (work_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "assets": assets,
                        "dates": dates,
                        "feature_keys": feat_keys,
                    }
                ),
                encoding="utf-8",
            )

            scrubbed_env = {
                "PATH": os.environ.get("PATH", "/usr/bin:/bin"),
                "PYTHONNOUSERSITE": "1",
                "OPENBLAS_NUM_THREADS": "1",
                "OMP_NUM_THREADS": "1",
            }
            cpu_limit = self.max_cpu_seconds
            mem_bytes = self.max_memory_mb * 1024 * 1024

            def _apply_limits() -> None:
                try:
                    import resource

                    resource.setrlimit(resource.RLIMIT_CPU, (cpu_limit, cpu_limit))
                    if sys.platform.startswith("linux"):
                        resource.setrlimit(resource.RLIMIT_AS, (mem_bytes, mem_bytes))
                except (ImportError, OSError, ValueError):
                    pass

            cmd = [
                sys.executable,
                "-I",
                str(work_dir / "_runner.py"),
                json.dumps(
                    sorted(DEFAULT_ALLOWED_IMPORTS | self.ast_validator.allowed_imports)
                ),
                str(work_dir),
            ]
            try:
                proc = subprocess.run(
                    cmd,
                    cwd=work_dir,
                    env=scrubbed_env,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    preexec_fn=_apply_limits if os.name == "posix" else None,
                    check=False,
                )
            except subprocess.TimeoutExpired:
                return SandboxExecutionResult(
                    ok=False,
                    error=f"Execution timed out after {self.timeout_seconds:.1f}s.",
                    elapsed_seconds=time.perf_counter() - t0,
                    timed_out=True,
                )

            elapsed = time.perf_counter() - t0
            out_file = work_dir / "output.json"
            if proc.returncode != 0 or not out_file.exists():
                stderr_txt = (proc.stderr or proc.stdout or "").strip()
                mem_err = "MemoryError" in stderr_txt or proc.returncode in (-9, 137)
                return SandboxExecutionResult(
                    ok=False,
                    error=stderr_txt[:400]
                    or f"Subprocess exited with {proc.returncode}",
                    elapsed_seconds=elapsed,
                    memory_exceeded=mem_err,
                )

            payload = json.loads(out_file.read_text(encoding="utf-8"))
            vec = np.asarray(payload["values"], dtype=np.float64)
            return SandboxExecutionResult(ok=True, values=vec, elapsed_seconds=elapsed)

    def execute_alpha(
        self,
        source: str,
        prices: pd.DataFrame,
        features: Mapping[str, pd.DataFrame] | None = None,
    ) -> SandboxExecutionResult:
        """Execute Track 1 ``compute_alpha(prices, features)`` safely."""
        return self._run_isolated(
            mode="alpha",
            required_fn="compute_alpha",
            source=source,
            prices=prices,
            features=features,
        )

    def execute_weights(
        self,
        source: str,
        prices: pd.DataFrame,
        cov: pd.DataFrame,
        mu: pd.Series,
        features: Mapping[str, pd.DataFrame] | None = None,
    ) -> SandboxExecutionResult:
        """Execute Track 2 ``compute_weights(prices, cov, mu, features)`` safely."""
        return self._run_isolated(
            mode="weights",
            required_fn="compute_weights",
            source=source,
            prices=prices,
            features=features,
            cov=cov,
            mu=mu,
        )


class DockerSandbox(BaseCodeSandbox):
    """Hardened Docker container execution sandbox (--network=none, --read-only, --cap-drop=ALL)."""

    def __init__(
        self,
        *,
        image: str = "python:3.11-slim",
        timeout_seconds: float = 10.0,
        max_memory_mb: int = 512,
        cpus: float = 1.0,
        ast_validator: ASTSafetyValidator | None = None,
    ) -> None:
        super().__init__(ast_validator=ast_validator)
        self.image = image
        self.timeout_seconds = max(0.5, float(timeout_seconds))
        self.max_memory_mb = max(64, int(max_memory_mb))
        self.cpus = max(0.1, float(cpus))

    def build_command(self, work_dir: Path) -> list[str]:
        """Build hardened non-networked read-only ``docker run`` invocation."""
        allowed = json.dumps(
            sorted(DEFAULT_ALLOWED_IMPORTS | self.ast_validator.allowed_imports)
        )
        return [
            "docker",
            "run",
            "--rm",
            "--network=none",
            "--read-only",
            "--cap-drop=ALL",
            "--pids-limit=64",
            f"--memory={self.max_memory_mb}m",
            f"--cpus={self.cpus:.2f}",
            "--tmpfs",
            "/tmp:size=64m",
            "-v",
            f"{work_dir}:/work:rw",
            self.image,
            "python",
            "-I",
            "/work/_runner.py",
            allowed,
            "/work",
        ]

    def _run_container(
        self,
        *,
        mode: str,
        required_fn: str,
        source: str,
        prices: pd.DataFrame,
        features: Mapping[str, pd.DataFrame] | None = None,
        cov: pd.DataFrame | None = None,
        mu: pd.Series | None = None,
    ) -> SandboxExecutionResult:
        t0 = time.perf_counter()
        report = self.ast_validator.validate(source, required_function=required_fn)
        if not report.is_safe:
            return SandboxExecutionResult(
                ok=False,
                error=f"AST validation failed: {', '.join(report.violations)}",
                elapsed_seconds=time.perf_counter() - t0,
            )

        assets = [str(c) for c in prices.columns]
        dates = [
            pd.Timestamp(ts).tz_localize("UTC").isoformat()
            if pd.Timestamp(ts).tzinfo is None
            else pd.Timestamp(ts).tz_convert("UTC").isoformat()
            for ts in prices.index
        ]
        arrays: dict[str, np.ndarray] = {"prices": prices.to_numpy(dtype=np.float64)}
        feat_keys: list[str] = []
        if features:
            for k, df in features.items():
                if isinstance(df, pd.DataFrame):
                    arrays[f"feat_{k}"] = (
                        df.reindex(index=prices.index, columns=assets)
                        .fillna(0.0)
                        .to_numpy(dtype=np.float64)
                    )
                    feat_keys.append(str(k))
        if cov is not None:
            arrays["cov"] = (
                cov.reindex(index=assets, columns=assets)
                .fillna(0.0)
                .to_numpy(dtype=np.float64)
            )
        if mu is not None:
            arrays["mu"] = mu.reindex(assets).fillna(0.0).to_numpy(dtype=np.float64)

        with tempfile.TemporaryDirectory(prefix="pyalloq_docker_evo_") as tmp_str:
            work_dir = Path(tmp_str)
            (work_dir / "candidate.py").write_text(source, encoding="utf-8")
            (work_dir / "_runner.py").write_text(_ISOLATED_RUNNER, encoding="utf-8")
            cast(Any, np.savez)(work_dir / "inputs.npz", **arrays)
            (work_dir / "meta.json").write_text(
                json.dumps(
                    {
                        "mode": mode,
                        "assets": assets,
                        "dates": dates,
                        "feature_keys": feat_keys,
                    }
                ),
                encoding="utf-8",
            )
            cmd = self.build_command(work_dir)
            try:
                proc = subprocess.run(
                    cmd,
                    capture_output=True,
                    text=True,
                    timeout=self.timeout_seconds,
                    check=False,
                )
            except FileNotFoundError:
                return SandboxExecutionResult(
                    ok=False,
                    error="Docker CLI binary not found on host.",
                    elapsed_seconds=time.perf_counter() - t0,
                )
            except subprocess.TimeoutExpired:
                return SandboxExecutionResult(
                    ok=False,
                    error=f"Docker execution timed out after {self.timeout_seconds:.1f}s.",
                    elapsed_seconds=time.perf_counter() - t0,
                    timed_out=True,
                )

            elapsed = time.perf_counter() - t0
            out_file = work_dir / "output.json"
            if proc.returncode != 0 or not out_file.exists():
                return SandboxExecutionResult(
                    ok=False,
                    error=(proc.stderr or proc.stdout or "").strip()[:400],
                    elapsed_seconds=elapsed,
                )
            payload = json.loads(out_file.read_text(encoding="utf-8"))
            return SandboxExecutionResult(
                ok=True,
                values=np.asarray(payload["values"], dtype=np.float64),
                elapsed_seconds=elapsed,
            )

    def execute_alpha(
        self,
        source: str,
        prices: pd.DataFrame,
        features: Mapping[str, pd.DataFrame] | None = None,
    ) -> SandboxExecutionResult:
        """Execute Track 1 ``compute_alpha`` inside Docker."""
        return self._run_container(
            mode="alpha",
            required_fn="compute_alpha",
            source=source,
            prices=prices,
            features=features,
        )

    def execute_weights(
        self,
        source: str,
        prices: pd.DataFrame,
        cov: pd.DataFrame,
        mu: pd.Series,
        features: Mapping[str, pd.DataFrame] | None = None,
    ) -> SandboxExecutionResult:
        """Execute Track 2 ``compute_weights`` inside Docker."""
        return self._run_container(
            mode="weights",
            required_fn="compute_weights",
            source=source,
            prices=prices,
            features=features,
            cov=cov,
            mu=mu,
        )


__all__ = [
    "BaseCodeSandbox",
    "DockerSandbox",
    "SandboxExecutionResult",
    "SubprocessSandbox",
]
