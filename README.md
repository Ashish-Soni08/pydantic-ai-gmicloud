# pydantic-ai-gmicloud

[![PyPI](https://img.shields.io/pypi/v/pydantic-ai-gmicloud.svg)](https://pypi.org/project/pydantic-ai-gmicloud/)

Standalone **PydanticAI v2** integration for **GMI Cloud**, providing first-class support for:

1. **GMI Cloud Inference Engine** (`GMICloudProvider`, `GMICloudModel`, `GMICloudModelSettings`) — OpenAI-compatible chat completions at `https://api.gmi-serving.com/v1` with streaming, tool calling, structured outputs, `GMI_API_KEY` auto-discovery, optional multi-organization `X-Organization-ID` headers, typed GMI inference parameters (`gmi_top_k`, `gmi_ignore_eos`, `gmi_context_length_exceeded_behavior`), and typed live model catalog discovery (`GET /v1/models`).
2. **GMI Router** (`GMIRouterModel`, `GMIRouterModelSettings`, `GMIRoutingMetadata`, `extract_routing_metadata`) — Native PydanticAI `Model` subclass for `POST https://console.gmicloud.ai/api/v1/ie/recommendation/autoroute` with `cost`, `balanced`, and `quality` modes, incremental UTF-8 SSE streaming, prompted structured outputs (`output_type=MyModel`), and structured routing attribution on every `ModelResponse`.
3. **Optional AgentBox / Sandbox Toolset** (`AgentBoxToolset`, extra `[agentbox]`) — Leak-proof PydanticAI `AbstractToolset` backed by `gmi-sandbox-sdk` (`AsyncSandboxClient`) with isolated shell execution, file read/write, optional egress allowlists, deterministic output truncation, path traversal protection, and shielded cancellation teardown.

## Requirements

- Python `>= 3.11`
- `pydantic-ai-slim[openai] >= 2.79.0, < 3`
- Optional `[agentbox]` extra: `gmi-sandbox-sdk >= 1.4.0, < 2`

## Installation

Install from [PyPI](https://pypi.org/project/pydantic-ai-gmicloud/):

```bash
pip install pydantic-ai-gmicloud
```

With optional AgentBox sandbox toolset support (`[agentbox]` extra):

```bash
pip install "pydantic-ai-gmicloud[agentbox]"
```

### Install from source

To install the latest development version directly from GitHub:

```bash
pip install git+https://github.com/Ashish-Soni08/pydantic-ai-gmicloud.git
# Or with AgentBox support:
pip install "pydantic-ai-gmicloud[agentbox] @ git+https://github.com/Ashish-Soni08/pydantic-ai-gmicloud.git"
```

Or from a local checkout with `pip install .` (or `pip install ".[agentbox]"`).

## Quickstart

### 1. GMI Cloud Inference Engine

Set your GMI Cloud API key from [console.gmicloud.ai](https://console.gmicloud.ai):

```bash
export GMI_API_KEY="your-gmi-api-key"
# Optional for multi-organization accounts:
# export GMI_ORGANIZATION_ID="your-org-id"
```

```python
import asyncio
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai_gmicloud import GMICloudModel, GMICloudModelSettings, GMICloudProvider


class Answer(BaseModel):
    summary: str
    confidence: float


async def main() -> None:
    provider = GMICloudProvider()

    # Discover live case-sensitive model IDs from GET /v1/models
    models = await provider.list_models()
    print(f"Found {len(models)} models")

    model = GMICloudModel(
        "deepseek-ai/DeepSeek-V3.2",
        provider=provider,
        settings=GMICloudModelSettings(
            max_tokens=256,
            gmi_top_k=40,
            gmi_context_length_exceeded_behavior="error",
        ),
    )

    agent = Agent(model, output_type=Answer)
    result = await agent.run("Explain GMI Cloud Inference Engine in one sentence.")
    print(result.output)


asyncio.run(main())
```

> **Note on model IDs & token budgets:** Model IDs on GMI Cloud are case-sensitive (for example, `Qwen/Qwen3.8-27B` and `deepseek-ai/DeepSeek-V3.2`). Use `await provider.list_models()` to inspect live IDs for your account. For reasoning-capable models, set `max_tokens >= 256` so reasoning tokens do not exhaust the output budget.

### 2. GMI Router (`/autoroute`)

`GMIRouterModel` speaks GMI Router's `/autoroute` endpoint natively in `cost`, `balanced`, or `quality` mode and attaches `GMIRoutingMetadata` (`selected_model`, `task_type`, `selected_mode`, `fallback_models`, `recommendation_id`) to every `ModelResponse`:

```python
import asyncio
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai_gmicloud import (
    GMIRouterModel,
    GMIRouterModelSettings,
    extract_routing_metadata,
)


class TicketTriage(BaseModel):
    category: str
    priority: str


async def main() -> None:
    agent = Agent(GMIRouterModel("balanced"), output_type=TicketTriage)
    result = await agent.run(
        "Classify: Production webhook returning 502 after deployment.",
        model_settings=GMIRouterModelSettings(gmi_router_mode="quality"),
    )
    print(result.output)
    print(extract_routing_metadata(result))


asyncio.run(main())
```

> **Tool calling note:** GMI Router's `/autoroute` endpoint ignores unknown request fields and does not accept tool definitions. Attaching function tools to `GMIRouterModel` raises `ModelFeatureUnsupportedError` before any network request is made; use `GMICloudModel` for tool-calling agents.

### 3. Optional AgentBox Sandbox Toolset (`[agentbox]`)

```bash
export GMI_API_KEY="your-gmi-api-key"
export GMI_SANDBOX_API_KEY="your-sandbox-api-key"
export GMI_SANDBOX_TEMPLATE_ID="your-template-id"
```

```python
import asyncio
import os
from pydantic_ai import Agent
from pydantic_ai_gmicloud import GMICloudModel
from pydantic_ai_gmicloud.agentbox import AgentBoxToolset, EgressPolicy


async def main() -> None:
    toolset = AgentBoxToolset.from_template(
        os.environ["GMI_SANDBOX_TEMPLATE_ID"],
        timeout=180,
        auto_delete=True,
        egress=EgressPolicy(),  # Blocks all outbound internet access
        max_output_chars=16_000,
    )

    agent = Agent(
        GMICloudModel("deepseek-ai/DeepSeek-V3.2"),
        toolsets=[toolset],
    )

    # Always use `async with agent:` so sandboxes are deleted on exit or cancellation.
    async with agent:
        result = await agent.run(
            "Write /workspace/check.py that prints 2 + 2 and run it."
        )
        print(result.output)


asyncio.run(main())
```

Exposed tools (default prefix `sandbox_`):
- `sandbox_run_command(command, cwd=None, timeout_seconds=25)`
- `sandbox_read_file(path)` (absolute paths only; rejects traversal segments)
- `sandbox_write_file(path, content)` (absolute paths only; rejects traversal segments)
- `sandbox_create_snapshot(name=None)` (registered only when `allow_snapshots=True`)

## Architecture

```text
src/pydantic_ai_gmicloud/
├── __init__.py       # Public exports and package version
├── _config.py        # Pure env, URL, header, and parameter boundary validators
├── _sse.py           # Pure incremental UTF-8 SSE parser for GMI Router streams
├── exceptions.py     # HTTP status & transport mapping to PydanticAI ModelAPIError
├── provider.py       # GMICloudProvider(Provider[AsyncOpenAI]) & GMIModelInfo
├── model.py          # GMICloudModel(OpenAIChatModel) & GMICloudModelSettings
├── router_types.py   # GMIRouterMode, GMIRoutingMetadata, extract_routing_metadata
├── router.py         # GMIRouterModel(Model) & GMIRouterStreamedResponse
└── agentbox.py       # Optional AgentBoxToolset(AbstractToolset) over gmi-sandbox-sdk
```

## Verification & Testing

### Automated Offline Test Suite

All automated unit and integration tests run offline with zero network calls and pass under `ruff`, `pyright` (strict mode), `mypy` (strict mode), and `pytest`:

```bash
pip install -e ".[dev,agentbox]"
ruff check src tests examples scripts
ruff format --check src tests examples scripts
pyright
mypy
pytest -v
```

### Live End-to-End Verification (Optional, Gated)

Live verification against GMI Cloud endpoints is gated behind `--confirm-live` so CI never spends credits automatically:

```bash
export GMI_API_KEY="your-gmi-api-key"
python scripts/verify_live.py --confirm-live
```

To also verify `AgentBoxToolset` end-to-end (including an automatic post-run check that zero test sandboxes remain running):

```bash
export GMI_SANDBOX_API_KEY="your-sandbox-api-key"
export GMI_SANDBOX_TEMPLATE_ID="your-template-id"
python scripts/verify_live.py --confirm-live --include-agentbox
```

## Releasing

Releases are automated via `.github/workflows/release.yml` using PyPI OIDC Trusted Publishing:

1. Update the version in `pyproject.toml` and `src/pydantic_ai_gmicloud/__init__.py`.
2. Add a matching release section to [CHANGELOG.md](CHANGELOG.md) and commit to `main`.
3. Push a matching tag (`git tag vX.Y.Z && git push origin vX.Y.Z`) to run checks, publish to PyPI, and create a GitHub Release.

## License

MIT — see [LICENSE](LICENSE).
