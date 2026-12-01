"""Adversarial security and IPS tests for Phase 4 code evolution sandboxes."""

from __future__ import annotations

import os
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from pyalloq_agents.evolution import (
    ASTSafetyValidator,
    DockerSandbox,
    SandboxedAllocator,
    SandboxedReturnEstimator,
    SubprocessSandbox,
)
from pyalloq_agents.evolution.ast_guard import ast_structural_similarity
from pyalloq_agents.schemas import IPSConstraintSchema
from pyalloq_core.data import MarketData


def _sample_market_data(n_days: int = 40, seed: int = 7) -> MarketData:
    rng = np.random.default_rng(seed)
    dates = pd.bdate_range("2024-01-02", periods=n_days, tz="UTC")
    rets = rng.normal(0.0005, 0.012, size=(n_days, 3))
    prices = pd.DataFrame(
        100.0 * np.exp(np.cumsum(rets, axis=0)),
        index=dates,
        columns=["AAA", "BBB", "CCC"],
    )
    return MarketData(prices=prices)


@pytest.mark.parametrize(
    ("bad_code", "expected_fragment"),
    [
        (
            "import os\ndef compute_alpha(prices, features):\n    os.system('echo hi')\n    return prices.iloc[-1]\n",
            "forbidden_import:os",
        ),
        (
            "import subprocess\ndef compute_alpha(prices, features):\n    return prices.iloc[-1]\n",
            "forbidden_import:subprocess",
        ),
        (
            "def compute_alpha(prices, features):\n    open('/etc/passwd')\n    return prices.iloc[-1]\n",
            "forbidden_call:open",
        ),
        (
            "def compute_alpha(prices, features):\n    eval('1+1')\n    return prices.iloc[-1]\n",
            "forbidden_call:eval",
        ),
        (
            "def compute_alpha(prices, features):\n    __import__('os')\n    return prices.iloc[-1]\n",
            "forbidden_call:__import__",
        ),
        (
            "def compute_alpha(prices, features):\n    x = ().__class__.__bases__[0].__subclasses__()\n    return prices.iloc[-1]\n",
            "forbidden_dunder_attr",
        ),
        (
            "from . import helper\ndef compute_alpha(prices, features):\n    return prices.iloc[-1]\n",
            "relative_import_forbidden",
        ),
        (
            "from numpy import *\ndef compute_alpha(prices, features):\n    return prices.iloc[-1]\n",
            "wildcard_import_forbidden",
        ),
        (
            "import numpy as np\ndef wrong_name(prices, features):\n    return prices.iloc[-1]\n",
            "missing_required_function:compute_alpha",
        ),
    ],
)
def test_ast_safety_validator_blocks_exploits(
    bad_code: str, expected_fragment: str
) -> None:
    validator = ASTSafetyValidator()
    report = validator.validate(bad_code, required_function="compute_alpha")
    assert not report.is_safe
    assert any(expected_fragment in v for v in report.violations)


def test_ast_safety_validator_enforces_size_and_depth_limits() -> None:
    validator = ASTSafetyValidator(max_nodes=40, max_depth=8)
    deep_expr = "x"
    for _ in range(12):
        deep_expr = f"({deep_expr} + 1)"
    code = f"def compute_alpha(prices, features):\n    x = 1\n    y = {deep_expr}\n    return prices.iloc[-1] * y\n"
    report = validator.validate(code, required_function="compute_alpha")
    assert not report.is_safe
    assert any("ast_depth_limit_exceeded" in v for v in report.violations)


def test_ast_structural_similarity_invariant_to_renaming() -> None:
    src_a = (
        "import numpy as np\n"
        "def compute_alpha(prices, features):\n"
        "    mom = prices.pct_change(10).iloc[-1].fillna(0.0)\n"
        "    return mom * 0.1\n"
    )
    src_b = (
        "import numpy as np\n"
        "def compute_alpha(prices, features):\n"
        "    signal = prices.pct_change(25).iloc[-1].fillna(0.0)\n"
        "    return signal * 0.2\n"
    )
    src_c = (
        "import numpy as np\n"
        "def compute_alpha(prices, features):\n"
        "    if len(prices) > 5:\n"
        "        ema = prices.pct_change().ewm(span=8).mean().iloc[-1]\n"
        "        return ema.rank(pct=True) - 0.5\n"
        "    return prices.iloc[-1] * 0.0\n"
    )
    assert ast_structural_similarity(src_a, src_b) == pytest.approx(1.0)
    assert ast_structural_similarity(src_a, src_c) < 0.85


def test_subprocess_sandbox_executes_valid_alpha_and_weights() -> None:
    data = _sample_market_data()
    sandbox = SubprocessSandbox(timeout_seconds=10.0)

    alpha_src = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def compute_alpha(prices, features):\n"
        "    rets = prices.pct_change(5).iloc[-1].fillna(0.0)\n"
        "    return rets * 2.0\n"
    )
    res_alpha = sandbox.execute_alpha(alpha_src, data.prices, data.features)
    assert res_alpha.ok, res_alpha.error
    assert res_alpha.values is not None
    assert res_alpha.values.shape == (3,)
    assert np.all(np.isfinite(res_alpha.values))

    weights_src = (
        "import numpy as np\n"
        "import pandas as pd\n\n"
        "def compute_weights(prices, cov, mu, features):\n"
        "    vol = np.sqrt(np.maximum(cov.to_numpy().diagonal(), 1e-6))\n"
        "    w = 1.0 / vol\n"
        "    return pd.Series(w / w.sum(), index=prices.columns)\n"
    )
    cov = data.prices.pct_change().dropna().cov() * 252.0
    mu = data.prices.pct_change().dropna().mean() * 252.0
    res_w = sandbox.execute_weights(weights_src, data.prices, cov, mu, data.features)
    assert res_w.ok, res_w.error
    assert res_w.values is not None
    assert res_w.values.shape == (3,)
    assert pytest.approx(float(res_w.values.sum()), abs=1e-6) == 1.0


def test_subprocess_sandbox_timeout_nan_and_env_isolation(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    data = _sample_market_data(n_days=20)
    sandbox = SubprocessSandbox(timeout_seconds=0.8)

    # 1. Infinite loop wall-clock timeout
    loop_src = (
        "def compute_alpha(prices, features):\n"
        "    x = 0\n"
        "    while True:\n"
        "        x += 1\n"
        "    return prices.iloc[-1]\n"
    )
    res_loop = sandbox.execute_alpha(loop_src, data.prices)
    assert not res_loop.ok
    assert res_loop.timed_out

    # 2. NaN/Inf output rejection
    nan_src = (
        "import numpy as np\n"
        "def compute_alpha(prices, features):\n"
        "    return prices.iloc[-1] * np.nan\n"
    )
    res_nan = sandbox.execute_alpha(nan_src, data.prices)
    assert not res_nan.ok
    assert "nan" in res_nan.error.lower() or "non-finite" in res_nan.error.lower()

    # 3. Scrubbed parent environment isolation (cannot import os or see secret env)
    monkeypatch.setenv(
        "PYALLOQ_TEST_SENSITIVE_TOKEN", "top-secret-value"
    )  # pragma: allowlist secret
    assert (
        os.environ.get("PYALLOQ_TEST_SENSITIVE_TOKEN") == "top-secret-value"
    )  # pragma: allowlist secret
    probe_src = (
        "import os\ndef compute_alpha(prices, features):\n    return prices.iloc[-1]\n"
    )
    res_probe = sandbox.execute_alpha(probe_src, data.prices)
    assert not res_probe.ok
    assert "ast validation failed" in res_probe.error.lower()


def test_docker_sandbox_builds_hardened_command() -> None:
    docker = DockerSandbox(image="pyalloq/sandbox:test", timeout_seconds=4.0)
    cmd = docker.build_command(Path("/tmp/work_sandbox"))
    assert cmd[0] == "docker"
    assert "--network=none" in cmd
    assert "--read-only" in cmd
    assert "--cap-drop=ALL" in cmd
    assert "--pids-limit=64" in cmd
    assert "pyalloq/sandbox:test" in cmd


def test_sandboxed_wrappers_enforce_ips_projection_and_safe_fallback() -> None:
    data = _sample_market_data()
    sandbox = SubprocessSandbox(timeout_seconds=10.0)
    ips = IPSConstraintSchema(
        min_asset_weight=0.05,
        max_asset_weight=0.50,
        max_annual_volatility=0.30,
    )

    # Track 1 wrapper fallback when code fails
    broken_est = SandboxedReturnEstimator(
        "import os\ndef compute_alpha(prices, features):\n    return prices.iloc[-1]\n",
        sandbox=sandbox,
    )
    mu_fb = broken_est.estimate(data)
    assert len(mu_fb) == 3
    assert broken_est.last_error_

    # Track 2 wrapper projects extreme concentrated candidate weights onto IPS polytope
    concentrated_src = (
        "import pandas as pd\n"
        "def compute_weights(prices, cov, mu, features):\n"
        "    return pd.Series([0.98, 0.01, 0.01], index=prices.columns)\n"
    )
    alloc = SandboxedAllocator(concentrated_src, ips_schema=ips, sandbox=sandbox)
    opt = alloc.allocate(data)
    assert opt.weights.sum() == pytest.approx(1.0, abs=1e-4)
    assert opt.weights.max() <= 0.50 + 1e-4
    assert opt.weights.min() >= 0.05 - 1e-4
