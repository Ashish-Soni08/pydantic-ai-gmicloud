"""Example: GMI Router (/autoroute) modes, streaming, and routing metadata extraction.

Requires ``GMI_API_KEY`` in the environment.
"""

from __future__ import annotations

import asyncio

from pydantic import BaseModel
from pydantic_ai import Agent

from pydantic_ai_gmicloud import (
    GMIRouterModel,
    GMIRouterModelSettings,
    extract_routing_metadata,
)


class ReleaseNote(BaseModel):
    headline: str
    category: str


async def main() -> None:
    async with GMIRouterModel('cost') as model:
        agent = Agent(model)

        # Non-streaming routed call (cost mode)
        result = await agent.run('Explain why structured outputs help agent reliability in two sentences.')
        print('Cost-mode output:', result.output)
        print('Routing metadata:', extract_routing_metadata(result))

        # Per-request override to quality mode with streaming
        async with agent.run_stream(
            'Compare deterministic SSE parsing vs naive line splitting in two sentences.',
            model_settings=GMIRouterModelSettings(gmi_router_mode='quality'),
        ) as stream:
            async for delta in stream.stream_text(delta=True):
                print(delta, end='', flush=True)
            print()
            print('Stream routing metadata:', extract_routing_metadata(stream.response))

    # Prompted structured output over GMI Router
    async with GMIRouterModel('balanced') as structured_model:
        structured_agent = Agent(structured_model, output_type=ReleaseNote)
        note = await structured_agent.run('Write a short release note announcing a new PydanticAI provider.')
        print('Structured note:', note.output)
        print('Structured metadata:', extract_routing_metadata(note))


if __name__ == '__main__':
    asyncio.run(main())
