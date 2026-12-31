"""Example: PydanticAI Agent with isolated GMI Cloud AgentBox sandbox execution.

Requires the ``[agentbox]`` extra (``pip install "pydantic-ai-gmicloud[agentbox]"``)
plus ``GMI_API_KEY``, ``GMI_SANDBOX_API_KEY``, and ``GMI_SANDBOX_TEMPLATE_ID``.
"""

from __future__ import annotations

import asyncio
import os

from pydantic_ai import Agent

from pydantic_ai_gmicloud import GMICloudModel, GMICloudModelSettings
from pydantic_ai_gmicloud.agentbox import AgentBoxToolset, EgressPolicy


async def main() -> None:
    template_id = os.environ['GMI_SANDBOX_TEMPLATE_ID']

    model = GMICloudModel(
        'deepseek-ai/DeepSeek-V3.2',
        settings=GMICloudModelSettings(max_tokens=512),
    )
    sandbox_tools = AgentBoxToolset.from_template(
        template_id,
        timeout=180,
        auto_delete=True,
        egress=EgressPolicy(),  # Block all outbound internet traffic inside the sandbox
        max_output_chars=8_000,
    )

    agent = Agent(
        model,
        toolsets=[sandbox_tools],
        instructions='Write and run Python scripts inside /workspace using your sandbox tools.',
    )

    async with agent:
        result = await agent.run(
            'Write /workspace/fib.py that prints the first 10 Fibonacci numbers, run it, and report the output.'
        )
        print(result.output)


if __name__ == '__main__':
    asyncio.run(main())
