"""End-to-end offline tests for ``GMICloudModel`` with PydanticAI ``Agent``."""

from __future__ import annotations

import json
import traceback
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.exceptions import UserError

from pydantic_ai_gmicloud import GMICloudModel, GMICloudModelSettings, GMICloudProvider

from .conftest import TEST_API_KEY, json_response, make_mock_client, sse_response


class WeatherReport(BaseModel):
    city: str
    temp_c: int


def _chat_completion_payload(
    *,
    model: str,
    content: str | None = None,
    tool_calls: list[dict[str, Any]] | None = None,
    finish_reason: str = 'stop',
) -> dict[str, Any]:
    message: dict[str, Any] = {'role': 'assistant', 'content': content}
    if tool_calls is not None:
        message['tool_calls'] = tool_calls
    return {
        'id': 'chatcmpl-gmi-1',
        'object': 'chat.completion',
        'created': 1735000000,
        'model': model,
        'choices': [
            {
                'index': 0,
                'message': message,
                'finish_reason': finish_reason,
            }
        ],
        'usage': {
            'prompt_tokens': 12,
            'completion_tokens': 8,
            'total_tokens': 20,
        },
    }


@pytest.mark.asyncio
async def test_plain_text_completion_and_gmi_settings_forwarding() -> None:
    captured_bodies: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured_bodies.append(json.loads(request.content.decode('utf-8')))
        return json_response(
            _chat_completion_payload(
                model='deepseek-ai/DeepSeek-V3.2',
                content='Hello from GMI Cloud.',
            )
        )

    caller_extra: dict[str, Any] = {'repetition_penalty': 1.05}
    settings = GMICloudModelSettings(
        gmi_top_k=40,
        gmi_ignore_eos=False,
        gmi_context_length_exceeded_behavior='error',
        extra_body=caller_extra,
    )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        model = GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider, settings=settings)
        agent = Agent(model)
        result = await agent.run('Say hello')

    assert result.output == 'Hello from GMI Cloud.'
    assert len(captured_bodies) == 1
    body = captured_bodies[0]
    assert body['model'] == 'deepseek-ai/DeepSeek-V3.2'
    assert body['top_k'] == 40
    assert body['ignore_eos'] is False
    assert body['context_length_exceeded_behavior'] == 'error'
    assert body['repetition_penalty'] == 1.05
    assert 'gmi_top_k' not in body
    # Caller's original dict must not have been mutated.
    assert caller_extra == {'repetition_penalty': 1.05}


@pytest.mark.asyncio
async def test_streaming_deltas() -> None:
    chunk1 = json.dumps(
        {
            'id': 'cmpl-1',
            'object': 'chat.completion.chunk',
            'created': 1,
            'model': 'Qwen/Qwen3.8-27B',
            'choices': [{'index': 0, 'delta': {'role': 'assistant', 'content': 'Hel'}, 'finish_reason': None}],
        }
    )
    chunk2 = json.dumps(
        {
            'id': 'cmpl-1',
            'object': 'chat.completion.chunk',
            'created': 1,
            'model': 'Qwen/Qwen3.8-27B',
            'choices': [{'index': 0, 'delta': {'content': 'lo!'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 5, 'completion_tokens': 2, 'total_tokens': 7},
        }
    )
    chunks = [
        f'data: {chunk1}\n\n'.encode(),
        f'data: {chunk2}\n\n'.encode(),
        b'data: [DONE]\n\n',
    ]

    async with make_mock_client(lambda _req: sse_response(chunks)) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        agent = Agent(GMICloudModel('Qwen/Qwen3.8-27B', provider=provider))
        collected: list[str] = []
        async with agent.run_stream('Hi') as stream:
            async for piece in stream.stream_text(delta=True):
                collected.append(piece)
            final = await stream.get_output()

    assert ''.join(collected) == 'Hello!'
    assert final == 'Hello!'


@pytest.mark.asyncio
async def test_function_tool_calling_round_trip() -> None:
    turn = 0
    seen_tool_roles: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode('utf-8'))
        if turn == 1:
            assert any(t['function']['name'] == 'lookup_temp' for t in body['tools'])
            return json_response(
                _chat_completion_payload(
                    model='deepseek-ai/DeepSeek-V3.2',
                    content=None,
                    tool_calls=[
                        {
                            'id': 'call_1',
                            'type': 'function',
                            'function': {'name': 'lookup_temp', 'arguments': '{"city": "Tokyo"}'},
                        }
                    ],
                    finish_reason='tool_calls',
                )
            )
        seen_tool_roles.extend(m['role'] for m in body['messages'])
        return json_response(
            _chat_completion_payload(
                model='deepseek-ai/DeepSeek-V3.2',
                content='Tokyo is 22C.',
            )
        )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        agent = Agent(GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider))

        @agent.tool_plain
        def lookup_temp(city: str) -> str:
            return f'{city}: 22C'

        result = await agent.run('What is the temperature in Tokyo?')

    assert result.output == 'Tokyo is 22C.'
    assert turn == 2
    assert 'tool' in seen_tool_roles


@pytest.mark.asyncio
async def test_structured_output_validation() -> None:
    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode('utf-8'))
        # PydanticAI uses tool output or native output depending on model profile;
        # reply in whichever mode the request asked for.
        if body.get('tools'):
            tool_name = body['tools'][0]['function']['name']
            return json_response(
                _chat_completion_payload(
                    model='deepseek-ai/DeepSeek-V3.2',
                    content=None,
                    tool_calls=[
                        {
                            'id': 'call_out_1',
                            'type': 'function',
                            'function': {
                                'name': tool_name,
                                'arguments': '{"city": "Paris", "temp_c": 18}',
                            },
                        }
                    ],
                    finish_reason='tool_calls',
                )
            )
        return json_response(
            _chat_completion_payload(
                model='deepseek-ai/DeepSeek-V3.2',
                content='{"city": "Paris", "temp_c": 18}',
            )
        )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        agent = Agent(
            GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider),
            output_type=WeatherReport,
        )
        result = await agent.run('Weather in Paris')

    assert result.output == WeatherReport(city='Paris', temp_c=18)


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'bad_settings',
    [
        {'gmi_top_k': 0},
        {'gmi_top_k': 129},
        {'gmi_top_k': True},
        {'gmi_ignore_eos': 'yes'},
        {'gmi_context_length_exceeded_behavior': 'drop'},
    ],
)
async def test_invalid_gmi_settings_rejected_before_network(bad_settings: dict[str, Any]) -> None:
    called = False

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal called
        called = True
        return json_response({})

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        agent = Agent(GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider))
        with pytest.raises(UserError):
            await agent.run('Hi', model_settings=bad_settings)  # type: ignore[arg-type]

    assert called is False


@pytest.mark.parametrize(
    'bad_key',
    [
        'gmi-MODELSECRET-trailing ',
        ' gmi-MODELSECRET-leading',
        'gmi-MODELSECRET-nonascii-\u00e9',
    ],
)
def test_model_rejects_malformed_env_api_key_without_leaking_secret(
    monkeypatch: pytest.MonkeyPatch,
    bad_key: str,
) -> None:
    monkeypatch.setenv('GMI_API_KEY', bad_key)
    with pytest.raises(UserError) as exc_info:
        GMICloudModel('deepseek-ai/DeepSeek-V3.2')
    exc = exc_info.value
    assert exc.__cause__ is None
    secret_core = bad_key.strip()
    assert secret_core not in str(exc)
    assert secret_core not in repr(exc)
    assert secret_core not in ''.join(traceback.format_exception(exc))
