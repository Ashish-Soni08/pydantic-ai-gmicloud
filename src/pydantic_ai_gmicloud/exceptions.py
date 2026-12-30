"""HTTP status and transport error mapping into PydanticAI's exception hierarchy."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

import httpx2
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelAuthenticationError,
    ModelConnectionError,
    ModelHTTPError,
    ModelNotFoundError,
    ModelRateLimitError,
    ModelRequestRejectedError,
    ModelServerError,
    ModelTimeoutError,
)


def parse_retry_after(headers: Mapping[str, str] | None) -> float | None:
    """Parse a numeric ``Retry-After`` header value in seconds, if present."""
    if not headers:
        return None
    for key, value in headers.items():
        if key.lower() == 'retry-after':
            try:
                parsed = float(value.strip())
            except ValueError:
                return None
            return parsed if parsed >= 0 else None
    return None


def extract_error_message(body: object | None, *, default: str) -> tuple[str, str | None, str | None]:
    """Extract ``(message, provider_error_code, provider_error_type)`` from an API error body."""
    if isinstance(body, Mapping):
        body_map = cast(Mapping[str, Any], body)
        raw_error = body_map.get('error')
        if isinstance(raw_error, Mapping):
            err_map = cast(Mapping[str, Any], raw_error)
            msg = err_map.get('message') or err_map.get('detail') or default
            code = err_map.get('code')
            err_type = err_map.get('type')
            return (
                str(msg),
                str(code) if code is not None else None,
                str(err_type) if err_type is not None else None,
            )
        if isinstance(raw_error, str) and raw_error.strip():
            return raw_error.strip(), None, None
        for key in ('message', 'detail'):
            val = body_map.get(key)
            if isinstance(val, str) and val.strip():
                code = body_map.get('code')
                err_type = body_map.get('type')
                return (
                    val.strip(),
                    str(code) if code is not None else None,
                    str(err_type) if err_type is not None else None,
                )
    elif isinstance(body, str) and body.strip():
        return body.strip()[:500], None, None
    return default, None, None


def map_http_status_error(
    status_code: int,
    *,
    model_name: str,
    body: object | None,
    headers: Mapping[str, str] | None = None,
    recommendation_id: str | None = None,
    in_stream: bool = False,
) -> ModelAPIError:
    """Map an HTTP error status code to the appropriate PydanticAI ``ModelAPIError``."""
    default_msg = f'GMI Cloud API returned HTTP {status_code}.'
    message, code, err_type = extract_error_message(body, default=default_msg)
    if recommendation_id:
        message = f'{message} (recommendation_id={recommendation_id})'
    retry_after = parse_retry_after(headers)

    if status_code in (401, 403):
        return ModelAuthenticationError(
            model_name,
            message,
            body=body,
            provider_error_code=code,
            provider_error_type=err_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )
    if status_code == 404:
        return ModelNotFoundError(
            model_name,
            message,
            body=body,
            provider_error_code=code,
            provider_error_type=err_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )
    if status_code == 429:
        return ModelRateLimitError(
            model_name,
            message,
            body=body,
            provider_error_code=code,
            provider_error_type=err_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )
    if status_code in (400, 409, 413, 415, 422):
        return ModelRequestRejectedError(
            model_name,
            message,
            body=body,
            provider_error_code=code,
            provider_error_type=err_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )
    if status_code >= 500:
        return ModelServerError(
            model_name,
            message,
            body=body,
            provider_error_code=code,
            provider_error_type=err_type,
            retry_after=retry_after,
            in_stream=in_stream,
        )
    return ModelHTTPError(
        status_code,
        model_name,
        body=body,
        headers=headers,
        provider_error_code=code,
        provider_error_type=err_type,
        retry_after=retry_after,
        in_stream=in_stream,
    )


def map_transport_error(
    exc: Exception,
    *,
    model_name: str,
    recommendation_id: str | None = None,
    in_stream: bool = False,
) -> ModelAPIError:
    """Map an ``httpx2`` transport or timeout exception to a ``ModelAPIError``."""
    suffix = f' (recommendation_id={recommendation_id})' if recommendation_id else ''
    if isinstance(exc, httpx2.TimeoutException):
        return ModelTimeoutError(
            model_name,
            f'Request to GMI Cloud timed out: {exc}{suffix}',
            in_stream=in_stream,
        )
    return ModelConnectionError(
        model_name,
        f'Connection error communicating with GMI Cloud: {exc}{suffix}',
        in_stream=in_stream,
    )
