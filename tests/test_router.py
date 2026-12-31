"""End-to-end offline tests for ``GMIRouterModel`` and ``extract_routing_metadata``."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import traceback
from collections.abc import AsyncIterator, Generator
from contextlib import contextmanager
from typing import Any

import anyio
import httpx2
import pytest
from pydantic import BaseModel
from pydantic_ai import Agent
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    ModelHTTPError,
    ModelInvalidResponseError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    UnsupportedSettingWarning,
    UserError,
)
from pydantic_ai.messages import ModelMessage, ModelRequest, UserPromptPart
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.tools import ToolDefinition

from pydantic_ai_gmicloud import (
    GMIRouterModel,
    GMIRouterModelSettings,
    GMIRoutingMetadata,
    extract_routing_metadata,
)
from pydantic_ai_gmicloud.exceptions import extract_error_message, map_transport_error

from .conftest import TEST_API_KEY, json_response, make_mock_client, sse_response


class ContractSummary(BaseModel):
    vendor: str
    term_months: int


@contextmanager
def _local_keepalive_router_server() -> Generator[str]:
    payload = json.dumps(
        {
            'model': 'deepseek-ai/DeepSeek-V3.2',
            'message': {'role': 'assistant', 'content': 'Keepalive OK'},
            'routing_metadata': {
                'selected_model': 'deepseek-ai/DeepSeek-V3.2',
                'selected_mode': 'balanced',
                'recommendation_id': 'rec-keepalive',
            },
            'usage': {'prompt_tokens': 4, 'completion_tokens': 2, 'total_tokens': 6},
            'finish_reason': 'stop',
        }
    ).encode('utf-8')

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_POST(self) -> None:
            length = int(self.headers.get('Content-Length', '0'))
            if length > 0:
                self.rfile.read(length)
            self.send_response(200)
            self.send_header('Content-Type', 'application/json')
            self.send_header('Content-Length', str(len(payload)))
            self.send_header('Connection', 'keep-alive')
            self.end_headers()
            self.wfile.write(payload)

        def log_message(self, format: str, *args: object) -> None:
            del format, args

    server = http.server.ThreadingHTTPServer(('127.0.0.1', 0), Handler)
    thread = threading.Thread(target=server.serve_forever, daemon=True)
    thread.start()
    try:
        host, port = server.server_address[:2]
        yield f'http://{host!s}:{port}'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_router_requires_api_key_and_valid_mode_and_base_url() -> None:
    with pytest.raises(UserError, match='GMI_API_KEY'):
        GMIRouterModel('cost')
    with pytest.raises(UserError, match='mode'):
        GMIRouterModel('turbo', api_key=TEST_API_KEY)  # type: ignore[arg-type]
    with pytest.raises(UserError, match='base_url'):
        GMIRouterModel('cost', api_key=TEST_API_KEY, base_url='https://user:pass@console.gmicloud.ai/api')
    with pytest.raises(UserError, match='base_url'):
        GMIRouterModel('cost', api_key=TEST_API_KEY, base_url='https://console.gmicloud.ai/api?x=1')


@pytest.mark.parametrize(
    'bad_key',
    [
        'gmi-ROUTERSECRET-trailing ',
        ' gmi-ROUTERSECRET-leading',
        'gmi-ROUTERSECRET-nonascii-\u00e9',
    ],
)
def test_router_rejects_malformed_api_key_without_leaking_secret(bad_key: str) -> None:
    with pytest.raises(UserError) as exc_info:
        GMIRouterModel('balanced', api_key=bad_key)
    exc = exc_info.value
    assert exc.__cause__ is None
    secret_core = bad_key.strip()
    assert secret_core not in str(exc)
    assert secret_core not in repr(exc)
    assert secret_core not in ''.join(traceback.format_exception(exc))


def test_map_transport_error_redacts_bearer_tokens() -> None:
    secret = 'gmi-SUPERSECRET-999'
    raw_exc = httpx2.LocalProtocolError(f"Illegal header value b'Bearer {secret} '")
    mapped = map_transport_error(raw_exc, model_name='gmi-router/balanced')
    assert secret not in str(mapped)
    assert '[REDACTED]' in str(mapped)


def test_extract_error_message_strips_whitespace_only_messages() -> None:
    msg, code, err_type = extract_error_message(
        {'error': {'message': '   ', 'detail': 'Real detail', 'code': 'E1', 'type': 'bad_req'}},
        default='fallback',
    )
    assert msg == 'Real detail'
    assert code == 'E1'
    assert err_type == 'bad_req'

    msg2, _, _ = extract_error_message({'error': {'message': '\t\n '}}, default='fallback')
    assert msg2 == 'fallback'


def test_router_survives_multiple_asyncio_run_event_loops() -> None:
    with _local_keepalive_router_server() as base_url:
        agent = Agent(GMIRouterModel('balanced', api_key=TEST_API_KEY, base_url=base_url))
        res1 = asyncio.run(agent.run('hi 1'))
        res2 = asyncio.run(agent.run('hi 2'))
        res3 = agent.run_sync('hi 3')

    assert res1.output == 'Keepalive OK'
    assert res2.output == 'Keepalive OK'
    assert res3.output == 'Keepalive OK'


@pytest.mark.asyncio
async def test_router_concurrent_aenter_aexit_is_lock_safe() -> None:
    model = GMIRouterModel('balanced', api_key=TEST_API_KEY)
    await model.__aenter__()
    # Trigger creation of owned HTTP client.
    owned = model._get_http_client()  # pyright: ignore[reportPrivateUsage]
    assert owned.is_closed is False

    # Two concurrent exits when _entered_count == 1 must never underflow.
    async with anyio.create_task_group() as tg:
        tg.start_soon(model.__aexit__, None, None, None)
        tg.start_soon(model.__aexit__, None, None, None)

    assert model._entered_count == 0  # pyright: ignore[reportPrivateUsage]
    assert model._own_http_client is None  # pyright: ignore[reportPrivateUsage]
    assert owned.is_closed is True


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
    assert response.usage.unmeasured_requests == 0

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
async def test_streaming_autoroute_delivers_deltas_and_preserves_selected_model_when_metadata_omits_it() -> None:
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
    # Flat routing_metadata event omitting selected_model must keep delta's selected_model.
    meta_chunk = json.dumps(
        {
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
async def test_request_stream_does_not_hijack_caller_httpx_error_and_marks_prestream_errors() -> None:
    chunks = [
        b'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n',
        b'data: [DONE]\n\n',
    ]
    req: list[ModelMessage] = [ModelRequest(parts=[UserPromptPart(content='Hello')])]
    params = ModelRequestParameters()

    # 1. Caller exception raised inside `async with model.request_stream(...)` must NOT be hijacked.
    async with make_mock_client(lambda _req: sse_response(chunks)) as http_client:
        model = GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client)
        with pytest.raises(httpx2.ConnectError, match='unrelated caller webhook failed'):
            async with model.request_stream(req, None, params):
                raise httpx2.ConnectError('unrelated caller webhook failed')

    # 2. Pre-stream connection failure before headers arrive must have in_stream=False.
    def fail_connect(_request: httpx2.Request) -> httpx2.Response:
        raise httpx2.ConnectError('dns lookup failed')

    async with make_mock_client(fail_connect) as http_client:
        model = GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client)
        with pytest.raises(ModelConnectionError) as exc_info:
            async with model.request_stream(req, None, params):
                pass
    assert exc_info.value.in_stream is False

    # 3. Mid-stream transport failure while reading chunks must have in_stream=True.
    class _FailingStream(httpx2.AsyncByteStream):
        async def __aiter__(self) -> AsyncIterator[bytes]:
            yield b'data: {"choices":[{"delta":{"content":"Part 1"}}]}\n\n'
            raise httpx2.ReadError('socket reset mid-stream')

    def failing_sse(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status_code=200,
            headers={'content-type': 'text/event-stream'},
            stream=_FailingStream(),
        )

    async with make_mock_client(failing_sse) as http_client:
        model = GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client)
        with pytest.raises(ModelConnectionError) as mid_exc:
            async with model.request_stream(req, None, params) as stream:
                async for _ in stream:
                    pass
    assert mid_exc.value.in_stream is True


@pytest.mark.asyncio
async def test_redirect_3xx_maps_to_model_http_error_in_request_and_stream() -> None:
    def redirect_handler(_request: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status_code=302,
            headers={'Location': 'https://evil.example.com/steal', 'X-Recommendation-ID': 'rec-302'},
            content=b'Redirecting',
        )

    async with make_mock_client(redirect_handler) as http_client:
        agent = Agent(GMIRouterModel('balanced', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(ModelHTTPError) as req_exc:
            await agent.run('Test 302')
        assert req_exc.value.status_code == 302

        with pytest.raises(ModelHTTPError) as stream_exc:
            async with agent.run_stream('Test 302 stream') as stream:
                async for _ in stream.stream_text(delta=True):
                    pass
        assert stream_exc.value.status_code == 302


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'unsupported_setting',
    [
        {'stop_sequences': ['END']},
        {'extra_headers': {'X-Test': '1'}},
        {'extra_body': {'foo': 'bar'}},
        {'timeout': 5.0},
        {'max_retries': 1},
    ],
)
async def test_router_warns_on_unsupported_guarantee_settings(unsupported_setting: dict[str, Any]) -> None:
    async with make_mock_client(
        lambda _req: json_response(
            {
                'model': 'tencent/hy4-flash',
                'message': {'role': 'assistant', 'content': 'ok'},
                'routing_metadata': {'selected_model': 'tencent/hy4-flash'},
            }
        )
    ) as http_client:
        agent = Agent(GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(UnsupportedSettingWarning):
            await agent.run('Hello', model_settings=unsupported_setting)  # type: ignore[arg-type]


@pytest.mark.asyncio
async def test_unmeasured_requests_tracked_when_usage_omitted() -> None:
    # Non-streaming without usage
    async with make_mock_client(
        lambda _req: json_response(
            {
                'model': 'tencent/hy4-flash',
                'message': {'role': 'assistant', 'content': 'No usage here'},
                'routing_metadata': {'selected_model': 'tencent/hy4-flash'},
            }
        )
    ) as http_client:
        agent = Agent(GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client))
        res = await agent.run('Hi')
        assert res.response.usage.unmeasured_requests == 1

    # Streaming without usage
    chunks = [
        b'data: {"model":"tencent/hy4-flash","choices":[{"delta":{"content":"Hi"},"finish_reason":"stop"}]}\n\n',
        b'data: [DONE]\n\n',
    ]
    async with make_mock_client(lambda _req: sse_response(chunks)) as http_client:
        agent = Agent(GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client))
        async with agent.run_stream('Hi') as stream:
            await stream.get_output()
            assert stream.response.usage.unmeasured_requests == 1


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
async def test_empty_stream_raises_empty_response_error() -> None:
    chunks = [
        b'data: {"model":"tencent/hy4-flash","choices":[{"delta":{"content":""},"finish_reason":"stop"}]}\n\n',
        b'data: [DONE]\n\n',
    ]

    async with make_mock_client(
        lambda _req: sse_response(chunks, headers={'X-Recommendation-ID': 'rec-empty-1'})
    ) as http_client:
        agent = Agent(GMIRouterModel('cost', api_key=TEST_API_KEY, http_client=http_client))
        with pytest.raises(ModelEmptyResponseError, match='rec-empty-1'):
            async with agent.run_stream('Say nothing') as stream:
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
