"""Shared offline test fixtures for ``pydantic-ai-gmicloud``."""

from __future__ import annotations

import json
from collections.abc import AsyncIterator, Callable
from typing import Any

import httpx2
import pytest

TEST_API_KEY = 'gmi-test-key-000000000000'


@pytest.fixture(autouse=True)
def _clear_gmi_env(monkeypatch: pytest.MonkeyPatch) -> None:
    """Prevent host environment variables from leaking into offline tests."""
    for var in (
        'GMI_API_KEY',
        'GMI_ORGANIZATION_ID',
        'GMI_SANDBOX_API_KEY',
        'GMI_SANDBOX_IDC_NAME',
        'OPENAI_API_KEY',
    ):
        monkeypatch.delenv(var, raising=False)


def make_mock_client(handler: Callable[[httpx2.Request], httpx2.Response]) -> httpx2.AsyncClient:
    """Build an ``httpx2.AsyncClient`` backed by an offline ``MockTransport``."""
    return httpx2.AsyncClient(transport=httpx2.MockTransport(handler))


def json_response(
    payload: Any,
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    """Build an offline JSON ``httpx2.Response``."""
    merged_headers = {'content-type': 'application/json'}
    if headers:
        merged_headers.update(headers)
    return httpx2.Response(
        status_code=status_code,
        headers=merged_headers,
        content=json.dumps(payload).encode('utf-8'),
    )


class _ChunkedByteStream(httpx2.AsyncByteStream):
    def __init__(self, chunks: list[bytes]) -> None:
        self._chunks = chunks

    async def __aiter__(self) -> AsyncIterator[bytes]:
        for chunk in self._chunks:
            yield chunk


def sse_response(
    chunks: list[bytes],
    *,
    status_code: int = 200,
    headers: dict[str, str] | None = None,
) -> httpx2.Response:
    """Build an offline streaming SSE ``httpx2.Response`` yielding exact byte chunks."""
    merged_headers = {'content-type': 'text/event-stream'}
    if headers:
        merged_headers.update(headers)
    return httpx2.Response(
        status_code=status_code,
        headers=merged_headers,
        stream=_ChunkedByteStream(chunks),
    )
