# Installation

PyAlloq requires **Python 3.11+**.

---

## Using `uv` (Recommended)

[`uv`](https://docs.astral.sh/uv/) is the recommended package manager for PyAlloq.

```bash
uv add pyalloq
```

To also install optional machine learning or deep learning extras:

```bash
# Deep learning (PyTorch-based models)
uv add "pyalloq[dl]"

# Reinforcement learning (Stable-Baselines3 + Gymnasium)
uv add "pyalloq[rl]"

# All ML extras
uv add "pyalloq[all-ml]"
```

---

## Using `pip`

```bash
pip install pyalloq
```

With optional extras:

```bash
pip install "pyalloq[dl]"
pip install "pyalloq[rl]"
pip install "pyalloq[all-ml]"
```

---

## Development Installation (from source)

Clone the repository and install all workspace packages together:

```bash
git clone https://github.com/AlloqAlpha/pyalloq.git
cd pyalloq

# Install all workspace packages + dev dependencies
uv sync --all-extras
```

This installs `pyalloq`, `pyalloq-core`, `pyalloq-backtest`, `pyalloq-data-connector`, `pyalloq-features`, `pyalloq-simulation`, `pyalloq-viz`, and `pyalloq-agents` as editable workspace packages.

---

## Optional Dependencies

| Extra | Key packages | Use case |
|-------|-------------|----------|
| `[dl]` | `torch>=2.0`, `timesfm==3.0.1` | Deep learning & foundation model estimators |
| `[rl]` | `stable-baselines3`, `gymnasium` | Reinforcement learning allocators |
| `[all-ml]` | All of the above | Full ML stack |
| `pyalloq-agents[openai]` | `openai>=1.40` | Native OpenAI SDK adapter |
| `pyalloq-agents[gemini]` | `google-genai>=1.0` | Native Google Gemini SDK adapter |
| `pyalloq-agents[mistral]` | `mistralai>=1.0` | Native Mistral SDK adapter |
| `pyalloq-agents[langchain]` | `langchain-core>=0.3` | LangChain runnable/chat adapter |
| `pyalloq-agents[pydantic-ai]` | `pydantic-ai>=0.1` | Pydantic AI agent adapter |
| `pyalloq-agents[all-providers]` | All BYOM provider SDKs | Multi-provider evaluation suites |

To use Mistral AI's **Timestral** foundation models (`TimestralUnivariateReturnEstimator`, `TimestralMultivariateReturnEstimator`, `TimestralUnivariateViewGenerator`, `TimestralMultivariateViewGenerator`), install the standalone inference library from GitHub alongside `pyalloq[dl]`:

```bash
pip install git+https://github.com/mistralai/timestral.git
```

---

## Verify Installation

```python
import pyalloq
import pyalloq_agents
import pyalloq_core
import pyalloq_backtest
import pyalloq_data_connector
import pyalloq_simulation
import pyalloq_viz

print("PyAlloq installed successfully!")
```
