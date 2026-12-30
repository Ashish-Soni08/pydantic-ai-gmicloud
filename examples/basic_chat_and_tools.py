"""Example: GMI Cloud Inference Engine chat, streaming, tool calling, and structured output.

Requires ``GMI_API_KEY`` in the environment.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel
from pydantic_ai import Agent

from pydantic_ai_gmicloud import GMICloudModel, GMICloudModelSettings, GMICloudProvider


class CitySummary(BaseModel):
    city: str
    country: str
    fun_fact: str


async def main() -> None:
    async with GMICloudProvider() as provider:
        # 1. Discover live case-sensitive model IDs from GET /v1/models
        catalog = await provider.list_models()
        print(f'Available GMI Cloud models: {len(catalog)}')

        model = GMICloudModel(
            'deepseek-ai/DeepSeek-V3.2',
            provider=provider,
            settings=GMICloudModelSettings(
                max_tokens=256,
                gmi_top_k=40,
                gmi_context_length_exceeded_behavior='error',
            ),
        )

        # 2. Tool calling
        tool_agent = Agent(model)

        @tool_agent.tool_plain
        def convert_celsius_to_fahrenheit(celsius: float) -> float:
            """Convert Celsius to Fahrenheit."""
            return round(celsius * 9.0 / 5.0 + 32.0, 1)

        tool_result = await tool_agent.run('Convert 25C to Fahrenheit using your tool.')
        print('Tool result:', tool_result.output)

        # 3. Streaming
        async with tool_agent.run_stream('Give a one-sentence summary of PydanticAI.') as stream:
            async for chunk in stream.stream_text(delta=True):
                print(chunk, end='', flush=True)
            print()

        # 4. Structured output
        structured_agent = Agent(model, output_type=CitySummary)
        structured_result = await structured_agent.run('Summarize Kyoto, Japan.')
        print('Structured result:', structured_result.output)


if __name__ == '__main__':
    asyncio.run(main())
