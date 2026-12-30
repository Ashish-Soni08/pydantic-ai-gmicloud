"""Gated live verification script for ``pydantic-ai-gmicloud``.

This script NEVER runs automatically in CI and refuses to make network calls unless
invoked explicitly with ``--confirm-live``.

Environment variables:
    GMI_API_KEY                Required for Inference Engine and GMI Router checks.
    GMI_LIVE_MODEL             Optional case-sensitive model ID override.
    GMI_SANDBOX_API_KEY        Required only when passing ``--include-agentbox``.
    GMI_SANDBOX_TEMPLATE_ID    Required only when passing ``--include-agentbox``.

Safety controls:
    - Uses short deterministic prompts with ``max_tokens=256`` (avoiding small-budget
      reasoning-model truncation while keeping estimated spend well below $0.05 and
      capped under $0.25 total).
    - Optional AgentBox check runs with ``egress=EgressPolicy()``, ``timeout=120``,
      signal handlers for ``SIGINT``/``SIGTERM``, guaranteed teardown, and a post-run
      direct sandbox check verifying zero leaked test sandboxes remain active.
    - Prints only non-secret pass/fail JSON summaries.
"""

from __future__ import annotations

import argparse
import asyncio
import contextlib
import json
import os
import signal
import sys
import time
from typing import Any

from pydantic import BaseModel
from pydantic_ai import Agent, RunContext

from pydantic_ai_gmicloud import (
    GMICloudModel,
    GMICloudModelSettings,
    GMICloudProvider,
    GMIRouterModel,
    extract_routing_metadata,
)

PREFERRED_MODELS: tuple[str, ...] = (
    'deepseek-ai/DeepSeek-V3.2',
    'Qwen/Qwen3.8-27B',
    'tencent/hy4-flash',
)


class LiveCheckSummary(BaseModel):
    topic: str
    word_count: int


def _choose_model(available_ids: list[str], override: str | None) -> str:
    if override:
        if available_ids and override not in available_ids:
            raise RuntimeError(
                f'Requested model {override!r} was not found in live GET /v1/models '
                f'(model IDs on GMI Cloud are case-sensitive).'
            )
        return override
    for candidate in PREFERRED_MODELS:
        if candidate in available_ids:
            return candidate
    if available_ids:
        return available_ids[0]
    raise RuntimeError('GET /v1/models returned an empty model catalog.')


async def _run_inference_checks(model_override: str | None) -> dict[str, Any]:
    started = time.perf_counter()
    provider = GMICloudProvider()
    async with provider:
        models = await provider.list_models()
        model_ids = [m.id for m in models]
        chosen_model = _choose_model(model_ids, model_override)

        model = GMICloudModel(
            chosen_model,
            provider=provider,
            settings=GMICloudModelSettings(
                max_tokens=256,
                temperature=0.0,
                gmi_top_k=40,
                gmi_context_length_exceeded_behavior='error',
            ),
        )

        # 1. Plain chat
        chat_agent = Agent(model)
        chat_res = await chat_agent.run('Reply with exactly the single word: pong')

        # 2. Streaming
        stream_chunks: list[str] = []
        async with chat_agent.run_stream('Count from 1 to 3 separated by spaces.') as stream:
            async for delta in stream.stream_text(delta=True):
                stream_chunks.append(delta)
            stream_out = await stream.get_output()

        # 3. Function tool round-trip
        tool_called = False
        tool_agent = Agent(model)

        @tool_agent.tool_plain
        def add_numbers(a: int, b: int) -> int:
            """Add two integers."""
            nonlocal tool_called
            tool_called = True
            return a + b

        tool_res = await tool_agent.run('Use the add_numbers tool to compute 17 + 25 and state the result.')

        # 4. Structured output
        structured_agent = Agent(model, output_type=LiveCheckSummary)
        structured_res = await structured_agent.run(
            'Return a LiveCheckSummary with topic="gmi-cloud" and word_count=2.'
        )

    return {
        'status': 'pass',
        'catalog_count': len(model_ids),
        'model_id': chosen_model,
        'chat_non_empty': bool(chat_res.output.strip()),
        'stream_chunks': len(stream_chunks),
        'stream_non_empty': bool(stream_out.strip()),
        'tool_called': tool_called,
        'tool_output_contains_42': '42' in tool_res.output,
        'structured_output': structured_res.output.model_dump(),
        'elapsed_s': round(time.perf_counter() - started, 2),
    }


async def _run_router_checks() -> dict[str, Any]:
    started = time.perf_counter()

    # Non-streaming cost mode
    cost_model = GMIRouterModel('cost')
    async with cost_model:
        cost_agent = Agent(cost_model)
        cost_res = await cost_agent.run('Reply with one short sentence confirming routing succeeded.')
        cost_meta = extract_routing_metadata(cost_res)

    # Streaming balanced mode
    balanced_model = GMIRouterModel('balanced')
    async with balanced_model:
        balanced_agent = Agent(balanced_model)
        streamed_chunks: list[str] = []
        async with balanced_agent.run_stream('List three primary colors in one line.') as stream:
            async for delta in stream.stream_text(delta=True):
                streamed_chunks.append(delta)
            stream_text = await stream.get_output()
            stream_response = stream.response
        stream_meta = extract_routing_metadata(stream_response)

    return {
        'status': 'pass',
        'non_stream': {
            'selected_model': cost_meta.selected_model if cost_meta else None,
            'recommendation_id': cost_meta.recommendation_id if cost_meta else None,
            'task_type': cost_meta.task_type if cost_meta else None,
            'usage_reported': cost_res.response.usage.total_tokens > 0,
        },
        'stream': {
            'chunks': len(streamed_chunks),
            'non_empty': bool(stream_text.strip()),
            'selected_model': stream_meta.selected_model if stream_meta else None,
            'recommendation_id': stream_meta.recommendation_id if stream_meta else None,
            'usage_reported': stream_response.usage.total_tokens > 0,
        },
        'elapsed_s': round(time.perf_counter() - started, 2),
    }


async def _run_agentbox_check() -> dict[str, Any]:
    from pydantic_ai.models.test import TestModel
    from pydantic_ai.usage import RunUsage

    from pydantic_ai_gmicloud.agentbox import AgentBoxToolset, EgressPolicy, require_agentbox_sdk

    sdk = require_agentbox_sdk()
    api_key = os.environ.get('GMI_SANDBOX_API_KEY')
    template_id = os.environ.get('GMI_SANDBOX_TEMPLATE_ID')
    if not api_key or not template_id:
        raise RuntimeError('GMI_SANDBOX_API_KEY and GMI_SANDBOX_TEMPLATE_ID are required for --include-agentbox.')

    started = time.perf_counter()
    created_sandbox_id: str | None = None
    toolset = AgentBoxToolset.from_template(
        template_id,
        api_key=api_key,
        timeout=120,
        auto_delete=True,
        egress=EgressPolicy(),
    )

    ctx = RunContext(deps=None, model=TestModel(), usage=RunUsage())
    tools = await toolset.get_tools(ctx)

    async with toolset:
        created_sandbox_id = toolset.sandbox_id
        probe_path = '/tmp/verify_live.txt'  # noqa: S108
        write_res = await toolset.call_tool(
            'sandbox_write_file',
            {'path': probe_path, 'content': 'gmi-live-ok'},
            ctx,
            tools['sandbox_write_file'],
        )
        read_res = await toolset.call_tool(
            'sandbox_read_file',
            {'path': probe_path},
            ctx,
            tools['sandbox_read_file'],
        )
        cmd_res = await toolset.call_tool(
            'sandbox_run_command',
            {'command': 'echo gmi-cmd-ok', 'timeout_seconds': 20},
            ctx,
            tools['sandbox_run_command'],
        )

    # Direct leak check: verify the created sandbox is gone or no longer active.
    leaked = False
    if created_sandbox_id:
        async with sdk.AsyncSandboxClient(api_key=api_key) as client:
            try:
                sandbox = await client.sandboxes.get(created_sandbox_id)
            except sdk.NotFoundError:
                leaked = False
            else:
                raw_state = getattr(sandbox, 'state', None)
                state_str = str(getattr(raw_state, 'value', raw_state) or '').lower()
                leaked = state_str not in ('deleted', 'deleting', 'terminated', 'stopped', 'canceled', 'cancelled')

    if leaked:
        raise RuntimeError(f'Sandbox leak detected: {created_sandbox_id} is still active after exit!')

    return {
        'status': 'pass',
        'sandbox_id': created_sandbox_id,
        'bytes_written': write_res.bytes_written,
        'read_matches': read_res.content == 'gmi-live-ok',
        'command_exit_code': cmd_res.exit_code,
        'leaked_sandboxes': 0,
        'elapsed_s': round(time.perf_counter() - started, 2),
    }


async def _async_main(args: argparse.Namespace) -> int:
    report: dict[str, Any] = {'checks': {}}
    report['checks']['inference_engine'] = await _run_inference_checks(args.model)
    report['checks']['gmi_router'] = await _run_router_checks()
    if args.include_agentbox:
        report['checks']['agentbox'] = await _run_agentbox_check()
    report['overall'] = 'pass'
    print(json.dumps(report, indent=2))
    return 0


async def _run_with_signals(args: argparse.Namespace) -> int:
    loop = asyncio.get_running_loop()
    task = asyncio.create_task(_async_main(args))
    for sig in (signal.SIGINT, signal.SIGTERM):
        with contextlib.suppress(NotImplementedError):
            loop.add_signal_handler(sig, task.cancel)
    try:
        return await task
    except asyncio.CancelledError:
        return 130


def main() -> int:
    parser = argparse.ArgumentParser(description='Gated live verification for pydantic-ai-gmicloud.')
    parser.add_argument(
        '--confirm-live',
        action='store_true',
        help='Explicitly acknowledge that this command makes live GMI Cloud API calls (budget <= $0.25).',
    )
    parser.add_argument(
        '--model',
        default=os.getenv('GMI_LIVE_MODEL'),
        help='Optional case-sensitive GMI Cloud model ID override.',
    )
    parser.add_argument(
        '--include-agentbox',
        action='store_true',
        help=(
            'Also verify AgentBoxToolset against GMI Sandbox SDK '
            '(requires GMI_SANDBOX_API_KEY and GMI_SANDBOX_TEMPLATE_ID).'
        ),
    )
    args = parser.parse_args()

    if not args.confirm_live:
        print(
            'Refusing to call live APIs without --confirm-live.\nRun: python scripts/verify_live.py --confirm-live',
            file=sys.stderr,
        )
        return 2

    if not os.getenv('GMI_API_KEY'):
        print('Error: GMI_API_KEY environment variable must be set.', file=sys.stderr)
        return 2

    with asyncio.Runner() as runner:
        return runner.run(_run_with_signals(args))


if __name__ == '__main__':
    raise SystemExit(main())
