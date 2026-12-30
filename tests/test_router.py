"""End-to-end offline tests for ``GMIRouterModel`` and ``extract_routing_metadata``."""

from __future__ import annotations

import json
from typing import Any

import httpx2
import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    ModelInvalidResponseError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    UserError,
)
from pydantic_ai.messages import ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from pydantic_ai_gmicloud import (
    GMIRouterModel,
    GMIRouterModelSettings,
    GMIRoutingMetadata,
    extract_routing_metadata,
)

from .conftest import TEST_API_KEY, json_response, make_mock_client, sse_response


class ContractSummary(BaseModel):
    vendor: str
    term_months: int


def test_router_requires_api_key_and_valid_mode() -> None:
    with pytest.raises(UserError, match='GMI_API_KEY'):
        GMIRouterModel('cost')
    with pytest.raises(UserError, match='mode'):
        GMIRouterModel('turbo', api_key=TEST_API_KEY)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_non_streaming_autoroute_parses_metadata_and_mode_override() -> None:
    captured_payloads: list[dict[str, Any]] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        assert request.url.path.endswith('/autoroute')
        assert request.headers['authorization'] == f'Bearer {TEST_API_KEY}'
        captured_payloads.append(json.loads(request.content.decode('utf-8')))
        return json_response(
            {
                'model': 'deepseek-ai/DeepSeek-V3.2',
                'message': {'role': 'assistant', 'content': 'Routed answer.'},
                'routing_metadata': {
                    'selected_model': 'deepseek-ai/DeepSeek-V3.2',
                    'task_type': 'general_qa',
                    'selected_mode': 'quality',
                    'fallback_models': ['Qwen/Qwen3.8-27B'],
                    'recommendation_id': 'rec-body-001',
                },
                'usage': {'prompt_tokens': 15, 'completion_tokens': 5, 'total_tokens': 20},
                'finish_reason': 'stop',
            },
            headers={'X-Recommendation-ID': 'rec-hdr-001'},
        )

    async with make_mock_client(handler) as http_client:
        model = GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client)
        agent = Agent(model)
        result = await agent.run(
            'Explain routing in one sentence.',
            model_settings=GMIRouterModelSettings(gmi_router_mode='quality'),
        )

    assert result.output == 'Routed answer.'
    assert len(captured_payloads) == 1
    assert captured_payloads[0]['mode'] == 'quality'
    assert captured_payloads[0]['stream'] is False

    response = result.response
    assert response.model_name == 'deepseek-ai/DeepSeek-V3.2'
    assert response.provider_name == 'gmi-router'
    assert response.provider_response_id == 'rec-body-001'
    assert response.finish_reason == 'stop'
    assert response.usage.input_tokens == 15
    assert response.usage.output_tokens == 5

    meta = extract_routing_metadata(result)
    assert meta == GMIRoutingMetadata(
        selected_model='deepseek-ai/DeepSeek-V3.2',
        task_type='general_qa',
        selected_mode='quality',
        fallback_models=('Qwen/Qwen3.8-27B',),
        recommendation_id='rec-body-001',
        header_recommendation_id='rec-hdr-001',
    )
    assert extract_routing_metadata(response) == meta


@pytest.mark.asyncio
async def test_streaming_autoroute_delivers_deltas_and_metadata() -> None:
    delta1 = json.dumps(
        {
            'model': 'Qwen/Qwen3.8-27B',
            'choices': [{'delta': {'content': 'Streamed '}, 'finish_reason': None}],
        }
    )
    delta2 = json.dumps(
        {
            'model': 'Qwen/Qwen3.8-27B',
            'choices': [{'delta': {'content': 'reply.'}, 'finish_reason': 'stop'}],
            'usage': {'prompt_tokens': 10, 'completion_tokens': 4, 'total_tokens': 14},
        }
    )
    meta_chunk = json.dumps(
        {
            'selected_model': 'Qwen/Qwen3.8-27B',
            'task_type': 'summarization',
            'selected_mode': 'balanced',
            'fallback_models': ['tencent/hy4-flash'],
            'recommendation_id': 'rec-stream-42',
        }
    )
    chunks = [
        f'data: {delta1}\n\n'.encode(),
        f'data: {delta2}\n\n'.encode(),
        b'event: routing_metadata\n',
        f'data: {meta_chunk}\n\n'.encode(),
        b'data: [DONE]\n\n',
    ]

    def handler(request: httpx2.Request) -> httpx2.Response:
        body = json.loads(request.content.decode('utf-8'))
        assert body['stream'] is True
        assert body['mode'] == 'balanced'
        return sse_response(chunks, headers={'X-Recommendation-ID': 'rec-stream-42'})

    async with make_mock_client(handler) as http_client:
        agent = Agent(GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client))
        deltas: list[str] = []
        async with agent.run_stream('Summarize this') as stream:
            async for delta in stream.stream_text(delta=True):
                deltas.append(delta)
            final_text = await stream.get_output()
            response = stream.response

    assert ''.join(deltas) == 'Streamed reply.'
    assert final_text == 'Streamed reply.'
    assert response.model_name == 'Qwen/Qwen3.8-27B'
    assert response.provider_response_id == 'rec-stream-42'
    meta = extract_routing_metadata(response)
    assert meta is not None
    assert meta.selected_model == 'Qwen/Qwen3.8-27B'
    assert meta.task_type == 'summarization'
    assert meta.fallback_models == ('tencent/hy4-flash',)


@pytest.mark.asyncio
async def test_mid_stream_error_preserves_recommendation_id() -> None:
    chunks = [
        b'data: {"choices":[{"delta":{"content":"Partial..."},"finish_reason":null}]}\n\n',
        b'event: error\ndata: {"error":{"message":"Upstream model crashed"}}\n\n',
    ]

    async with make_mock_client(
        lambda _req: sse_response(chunks, headers={'X-Recommendation-ID': 'rec-err-99'})
    ) as http_client:
        agent = Agent(GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(ModelAPIError) as exc_info:
            async with agent.run_stream('Generate text') as stream:
                async for _ in stream.stream_text(delta=True):
                    pass

    assert exc_info.value.in_stream is True
    assert 'rec-err-99' in str(exc_info.value)
    assert 'Upstream model crashed' in str(exc_info.value)


@pytest.mark.asyncio
async def test_missing_done_sentinel_raises_invalid_response() -> None:
    chunks = [
        b'data: {"choices":[{"delta":{"content":"Cut off mid-way"},"finish_reason":null}]}\n\n',
    ]

    async with make_mock_client(
        lambda _req: sse_response(chunks, headers={'X-Recommendation-ID': 'rec-trunc-7'})
    ) as http_client:
        agent = Agent(GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(ModelInvalidResponseError, match=r'\[DONE\]'):
            async with agent.run_stream('Tell a story') as stream:
                async for _ in stream.stream_text(delta=True):
                    pass


@pytest.mark.asyncio
async def test_prompted_structured_output_with_automatic_retry() -> None:
    attempts = 0
    seen_system_prompts: list[str] = []

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal attempts
        attempts += 1
        body = json.loads(request.content.decode('utf-8'))
        for msg in body['messages']:
            if msg['role'] == 'system':
                seen_system_prompts.append(msg['content'])

        if attempts == 1:
            # Return invalid JSON first to verify automatic retry feedback works over /autoroute.
            return json_response(
                {
                    'model': 'deepseek-ai/DeepSeek-V3.2',
                    'message': {'role': 'assistant', 'content': 'not valid json'},
                    'routing_metadata': {
                        'selected_model': 'deepseek-ai/DeepSeek-V3.2',
                        'selected_mode': 'balanced',
                        'recommendation_id': 'rec-retry-1',
                    },
                }
            )
        return json_response(
            {
                'model': 'deepseek-ai/DeepSeek-V3.2',
                'message': {'role': 'assistant', 'content': '{"vendor": "GMI Cloud", "term_months": 12}'},
                'routing_metadata': {
                    'selected_model': 'deepseek-ai/DeepSeek-V3.2',
                    'selected_mode': 'balanced',
                    'recommendation_id': 'rec-retry-2',
                },
            }
        )

    async with make_mock_client(handler) as http_client:
        agent = Agent(
            GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client),
            output_type=ContractSummary,
        )
        result = await agent.run('Extract contract summary for GMI Cloud 12 month plan.')

    assert attempts == 2
    assert result.output == ContractSummary(vendor='GMI Cloud', term_months=12)
    assert any('ContractSummary' in prompt or 'term_months' in prompt for prompt in seen_system_prompts)
    meta = extract_routing_metadata(result)
    assert meta is not None
    assert meta.recommendation_id == 'rec-retry-2'


@pytest.mark.asyncio
async def test_attaching_tools_fails_fast_before_http_request() -> None:
    network_called = False

    def handler(_request: httpx2.Request) -> httpx2.Response:
        nonlocal network_called
        network_called = True
        return json_response({})

    async with make_mock_client(handler) as http_client:
        agent = Agent(GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client))

        @agent.tool_plain
        def add(a: int, b: int) -> int:
            return a + b

        with pytest.raises(ModelFeatureUnsupportedError):
            await agent.run('Add 1 and 2')

        # Direct Model.request() call also fails fast with actionable GMICloudModel guidance.
        direct_model = GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client)
        params = ModelRequestParameters(
            function_tools=[
                ToolDefinition(name='add', description='Add', parameters_json_schema={'type': 'object'}),
            ]
        )
        with pytest.raises(ModelFeatureUnsupportedError, match='GMICloudModel'):
            await direct_model.request([ModelRequest(parts=[UserPromptPart(content='Add 1 and 2')])], None, params)

    assert network_called is False


@pytest.mark.asyncio
async def test_empty_assistant_message_raises_empty_response_error() -> None:
    async with make_mock_client(
        lambda _req: json_response(
            {
                'model': 'tencent/hy4-flash',
                'message': {'role': 'assistant', 'content': ''},
                'routing_metadata': {'selected_model': 'tencent/hy4-flash'},
            }
        )
    ) as http_client:
        agent = Agent(GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(ModelEmptyResponseError):
            await agent.run('Hello')


@pytest.mark.asyncio
@pytest.mark.parametrize(
    ('status_code', 'expected_exc'),
    [
        (401, ModelAuthenticationError),
        (404, ModelNotFoundError),
        (429, ModelRateLimitError),
        (400, ModelRequestRejectedError),
        (503, ModelServerError),
    ],
)
async def test_http_status_mapping(
    status_code: int,
    expected_exc: type[ModelAPIError],
) -> None:
    headers = {'X-Recommendation-ID': 'rec-status-1'}
    if status_code == 429:
        headers['Retry-After'] = '12.5'

    async with make_mock_client(
        lambda _req: json_response({'error': f'Error {status_code}'}, status_code=status_code, headers=headers)
    ) as http_client:
        agent = Agent(GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(expected_exc) as exc_info:
            await agent.run('Test status mapping')

    assert 'rec-status-1' in str(exc_info.value)
    if status_code == 429:
        assert exc_info.value.retry_after == 12.5
