# Changelog

All notable changes to `pydantic-ai-gmicloud` will be documented in this file.

The format is based on [Keep a Changelog](https://keepachangelog.com/en/1.1.0/),
and this project adheres to [Semantic Versioning](https://semver.org/spec/v2.0.0.html).

## [0.1.0]

### Added

- **GMI Cloud Inference Engine** (`GMICloudProvider`, `GMICloudModel`, `GMICloudModelSettings`, `GMIModelInfo`):
  - OpenAI-compatible chat completions against `https://api.gmi-serving.com/v1` with streaming, tool calling, and structured outputs.
  - Automatic `GMI_API_KEY` discovery, optional multi-organization `X-Organization-ID` header support (`GMI_ORGANIZATION_ID`), strict credential/URL header validation, and typed `GET /v1/models` live catalog discovery.
  - Typed GMI inference settings (`gmi_top_k`, `gmi_ignore_eos`, `gmi_context_length_exceeded_behavior`).
- **GMI Router (`/autoroute`)** (`GMIRouterModel`, `GMIRouterModelSettings`, `GMIRoutingMetadata`, `extract_routing_metadata`):
  - Native PydanticAI `Model` subclass supporting `cost`, `balanced`, and `quality` routing modes.
  - Incremental UTF-8 SSE streaming parser, prompted structured outputs (`output_type`), and structured routing attribution on every `ModelResponse`.
- **Optional AgentBox Sandbox Toolset** (`[agentbox]` extra, `AgentBoxToolset`, `EgressPolicy`):
  - PydanticAI `AbstractToolset` backed by `gmi-sandbox-sdk` with isolated shell execution, file read/write, optional snapshot creation, egress allowlists, deterministic output truncation, iterative path-traversal protection, and shielded cancellation teardown.
- **Error Handling & Security**:
  - Typed HTTP status and transport exception mapping to PydanticAI `ModelAPIError` subclasses with `Retry-After` parsing and Bearer token redaction.
- **Verification & Release Automation**:
  - Offline unit and integration test suite with strict `ruff`, `pyright`, and `mypy` verification across Python 3.11–3.13.
  - Automated tag-driven release workflow (`.github/workflows/release.yml`) for PyPI OIDC Trusted Publishing and GitHub Releases.
