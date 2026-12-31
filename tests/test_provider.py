"""Behavioral tests for ``GMICloudProvider`` and ``GMIModelInfo``."""

from __future__ import annotations

import asyncio
import http.server
import json
import threading
import traceback
from collections.abc import Generator
from contextlib import contextmanager

import httpx2
import pytest
from openai import AsyncOpenAI
from pydantic import SecretStr
from pydantic_ai.exceptions import (
    ModelAuthenticationError,
    ModelInvalidResponseError,
    UserError,
)
from pydantic_ai.profiles import InlineDefsJsonSchemaTransformer, JsonSchemaTransformer
from pydantic_ai.profiles.openai import OpenAIJsonSchemaTransformer

import pydantic_ai_gmicloud
from pydantic_ai_gmicloud import GMICloudProvider, GMIModelInfo

from .conftest import TEST_API_KEY, json_response, make_mock_client


@contextmanager
def _local_keepalive_models_server() -> Generator[str]:
    payload = json.dumps(
        {
            'object': 'list',
            'data': [{'id': 'deepseek-ai/DeepSeek-V3.2', 'owned_by': 'deepseek-ai', 'created': 1735000000}],
        }
    ).encode('utf-8')

    class Handler(http.server.BaseHTTPRequestHandler):
        protocol_version = 'HTTP/1.1'

        def do_GET(self) -> None:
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
        yield f'http://{host!s}:{port}/v1'
    finally:
        server.shutdown()
        server.server_close()
        thread.join(timeout=5)


def test_public_exports_exclude_dead_recommendation_id() -> None:
    assert 'RecommendationId' not in pydantic_ai_gmicloud.__all__
    assert not hasattr(pydantic_ai_gmicloud, 'RecommendationId')


def test_missing_api_key_raises_user_error_without_openai_fallback(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('OPENAI_API_KEY', 'sk-should-not-be-used')
    with pytest.raises(UserError, match='GMI_API_KEY'):
        GMICloudProvider()


def test_rejects_openai_client_combined_with_other_params() -> None:
    client = AsyncOpenAI(api_key=TEST_API_KEY, base_url='https://api.gmi-serving.com/v1')
    with pytest.raises(UserError, match='openai_client'):
        GMICloudProvider(openai_client=client, api_key=TEST_API_KEY)
    with pytest.raises(UserError, match='openai_client'):
        GMICloudProvider(openai_client=client, organization_id='org-123')


@pytest.mark.parametrize(
    'bad_key',
    [
        '',
        '   ',
        'bad\nkey',
        'bad\rkey',
        'bad\x00key',
        'gmi-SUPERSECRET-trailing ',
        ' gmi-SUPERSECRET-leading',
        'gmi-SUPERSECRET-nonascii-\u00e9',
    ],
)
def test_rejects_invalid_api_key_without_leaking_secret(bad_key: str) -> None:
    with pytest.raises(UserError) as exc_info:
        GMICloudProvider(api_key=bad_key)
    exc = exc_info.value
    assert exc.__cause__ is None
    formatted = ''.join(traceback.format_exception(exc))
    if bad_key.strip():
        secret_core = bad_key.strip()
        assert bad_key not in str(exc)
        assert secret_core not in str(exc)
        assert secret_core not in repr(exc)
        assert secret_core not in formatted


@pytest.mark.parametrize(
    'bad_url',
    [
        '',
        'ftp://api.gmi-serving.com/v1',
        'not-a-url',
        'https://api.gmi-serving.com/v1\nX-Injected: 1',
        ' https://api.gmi-serving.com/v1 ',
        'https://:443',
        'https://user:pass@api.gmi-serving.com/v1',
        'https://api.gmi-serving.com/v1?foo=1',
        'https://api.gmi-serving.com/v1#frag',
    ],
)
def test_rejects_invalid_base_url(bad_url: str) -> None:
    with pytest.raises(UserError, match='base_url'):
        GMICloudProvider(api_key=TEST_API_KEY, base_url=bad_url)


@pytest.mark.parametrize(
    'bad_org',
    [
        'org-1\r\nEvil: yes',
        'org-SECRET-trailing ',
        ' org-SECRET-leading',
        'org-SECRET-\u00e9',
    ],
)
def test_rejects_invalid_organization_id_without_leaking(bad_org: str) -> None:
    with pytest.raises(UserError, match='organization_id') as exc_info:
        GMICloudProvider(api_key=TEST_API_KEY, organization_id=bad_org)
    exc = exc_info.value
    assert exc.__cause__ is None
    assert bad_org.strip() not in str(exc)
    assert bad_org.strip() not in ''.join(traceback.format_exception(exc))


def test_default_http_client_disables_redirects_and_rejects_redirecting_client_with_org_id(
    monkeypatch: pytest.MonkeyPatch,
) -> None:
    default_provider = GMICloudProvider(api_key=TEST_API_KEY)
    assert default_provider._own_http_client is not None  # pyright: ignore[reportPrivateUsage]
    assert default_provider._own_http_client.follow_redirects is False  # pyright: ignore[reportPrivateUsage]

    redirect_client = httpx2.AsyncClient(follow_redirects=True)
    with pytest.raises(UserError, match='follow_redirects'):
        GMICloudProvider(
            api_key=TEST_API_KEY,
            organization_id='org-secret',
            http_client=redirect_client,
        )

    monkeypatch.setenv('GMI_ORGANIZATION_ID', 'org-from-env')
    with pytest.raises(UserError, match='follow_redirects'):
        GMICloudProvider(api_key=TEST_API_KEY, http_client=redirect_client)


def test_list_models_survives_multiple_asyncio_run_event_loops() -> None:
    with _local_keepalive_models_server() as base_url:
        provider = GMICloudProvider(api_key=TEST_API_KEY, base_url=base_url)
        first = asyncio.run(provider.list_models())
        second = asyncio.run(provider.list_models())

    assert len(first) == 1
    assert first[0].id == 'deepseek-ai/DeepSeek-V3.2'
    assert second == first


@pytest.mark.asyncio
async def test_emits_auth_and_organization_headers_and_lists_models() -> None:
    captured_headers: dict[str, str] = {}
    captured_url = ''

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal captured_url
        captured_url = str(request.url)
        captured_headers.update({k.lower(): v for k, v in request.headers.items()})
        return json_response(
            {
                'object': 'list',
                'data': [
                    {
                        'id': 'deepseek-ai/DeepSeek-V3.2',
                        'object': 'model',
                        'created': 1735000000,
                        'owned_by': 'deepseek-ai',
                    },
                    {
                        'id': 'Qwen/Qwen3.8-27B',
                        'object': 'model',
                        'created': 1735000100,
                        'owned_by': 'Qwen',
                    },
                ],
            }
        )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(
            api_key=SecretStr(TEST_API_KEY),
            organization_id='org_abc123',
            http_client=http_client,
        )
        assert provider.name == 'gmicloud'
        assert provider.base_url.rstrip('/') == 'https://api.gmi-serving.com/v1'

        models = await provider.list_models()

    assert captured_url == 'https://api.gmi-serving.com/v1/models'
    assert captured_headers['authorization'] == f'Bearer {TEST_API_KEY}'
    assert captured_headers['x-organization-id'] == 'org_abc123'
    assert models == [
        GMIModelInfo(id='deepseek-ai/DeepSeek-V3.2', owned_by='deepseek-ai', created=1735000000),
        GMIModelInfo(id='Qwen/Qwen3.8-27B', owned_by='Qwen', created=1735000100),
    ]


@pytest.mark.asyncio
async def test_reads_env_api_key_and_organization_id(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv('GMI_API_KEY', 'gmi-env-key')
    monkeypatch.setenv('GMI_ORGANIZATION_ID', 'org-from-env')
    captured: dict[str, str] = {}

    def handler(request: httpx2.Request) -> httpx2.Response:
        captured.update({k.lower(): v for k, v in request.headers.items()})
        return json_response({'object': 'list', 'data': [{'id': 'deepseek-ai/DeepSeek-V3.2'}]})

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(http_client=http_client)
        models = await provider.list_models()

    assert captured['authorization'] == 'Bearer gmi-env-key'
    assert captured['x-organization-id'] == 'org-from-env'
    assert len(models) == 1
    assert models[0].id == 'deepseek-ai/DeepSeek-V3.2'


@pytest.mark.asyncio
async def test_list_models_maps_http_errors_and_malformed_payloads() -> None:
    async with make_mock_client(
        lambda _req: json_response({'error': {'message': 'Invalid API key'}}, status_code=401)
    ) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        with pytest.raises(ModelAuthenticationError, match='Invalid API key'):
            await provider.list_models()

    async with make_mock_client(
        lambda _req: json_response({'object': 'list', 'data': [{'owned_by': 'missing-id'}]})
    ) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        with pytest.raises(ModelInvalidResponseError, match='id'):
            await provider.list_models()


@pytest.mark.asyncio
@pytest.mark.parametrize(
    'raw_body',
    [
        b'',
        b'{"data": [',
        b'\xff\xfe',
    ],
)
async def test_list_models_maps_malformed_or_empty_json_200_to_invalid_response_error(raw_body: bytes) -> None:
    def handler(_req: httpx2.Request) -> httpx2.Response:
        return httpx2.Response(
            status_code=200,
            headers={'content-type': 'application/json'},
            content=raw_body,
        )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        with pytest.raises(ModelInvalidResponseError, match='invalid JSON'):
            await provider.list_models()


@pytest.mark.parametrize(
    ('model_id', 'expected_transformer'),
    [
        ('deepseek-ai/DeepSeek-R1-0528', OpenAIJsonSchemaTransformer),
        ('Qwen/Qwen3.8-27B', InlineDefsJsonSchemaTransformer),
        ('anthropic/claude-sonnet-4.6', OpenAIJsonSchemaTransformer),
    ],
)
def test_model_profile_resolves_vendor_families(
    model_id: str,
    expected_transformer: type[JsonSchemaTransformer],
) -> None:
    profile = GMICloudProvider.model_profile(model_id)
    assert profile is not None
    assert profile.get('json_schema_transformer') is expected_transformer
