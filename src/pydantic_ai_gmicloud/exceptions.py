"""HTTP status and transport error mapping into PydanticAI's exception hierarchy."""

from __future__ import annotations

from collections.abc import Mapping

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

from ._config import extract_error_message, redact_credentials

__all__ = [
    'extract_error_message',
    'map_http_status_error',
    'map_transport_error',
    'parse_retry_after',
]

_STATUS_ERROR_CLASSES: dict[int, type[ModelAPIError]] = {
    400: ModelRequestRejectedError,
    401: ModelAuthenticationError,
    403: ModelAuthenticationError,
    404: ModelNotFoundError,
    409: ModelRequestRejectedError,
    413: ModelRequestRejectedError,
    415: ModelRequestRejectedError,
    422: ModelRequestRejectedError,
    429: ModelRateLimitError,
}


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

    error_cls = _STATUS_ERROR_CLASSES.get(status_code)
    if error_cls is None and status_code >= 500:
        error_cls = ModelServerError

    if error_cls is not None:
        return error_cls(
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
    detail = redact_credentials(str(exc))
    if isinstance(exc, httpx2.TimeoutException):
        return ModelTimeoutError(
            model_name,
            f'Request to GMI Cloud timed out: {detail}{suffix}',
            in_stream=in_stream,
        )
    return ModelConnectionError(
        model_name,
        f'Connection error communicating with GMI Cloud: {detail}{suffix}',
        in_stream=in_stream,
    )
