"""Boundary validation and configuration helpers for ``pydantic-ai-gmicloud``."""

from __future__ import annotations

import os
import re
from collections.abc import Mapping
from typing import Any, Literal, TypeAlias, cast
from urllib.parse import urlsplit

from pydantic import SecretStr
from pydantic_ai.exceptions import UserError

DEFAULT_INFERENCE_BASE_URL: str = 'https://api.gmi-serving.com/v1'
DEFAULT_ROUTER_BASE_URL: str = 'https://console.gmicloud.ai/api/v1/ie/recommendation'

ContextExceededBehavior: TypeAlias = Literal['truncate', 'error']
GMIRouterMode: TypeAlias = Literal['cost', 'balanced', 'quality']


def contains_control_chars(value: str) -> bool:
    """Return ``True`` if ``value`` contains ASCII control characters (0x00..0x1F or 0x7F)."""
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def as_str_mapping(value: object) -> Mapping[str, Any] | None:
    """Narrow an arbitrary object to ``Mapping[str, Any]`` when it is a ``Mapping``."""
    if isinstance(value, Mapping):
        return cast(Mapping[str, Any], value)
    return None


def as_object_list(value: object) -> list[object] | None:
    """Narrow an arbitrary object to ``list[object]`` when it is a ``list``."""
    if isinstance(value, list):
        return cast(list[object], value)
    return None


def as_object_items(value: object) -> tuple[object, ...] | None:
    """Narrow a ``list`` or ``tuple`` to ``tuple[object, ...]``."""
    if isinstance(value, (list, tuple)):
        return tuple(cast(list[object] | tuple[object, ...], value))
    return None


def _non_empty_str(value: object) -> str | None:
    if isinstance(value, str):
        stripped = value.strip()
        return stripped if stripped else None
    if value is not None:
        stripped = str(value).strip()
        return stripped if stripped else None
    return None


def extract_error_message(body: object | None, *, default: str) -> tuple[str, str | None, str | None]:
    """Extract ``(message, provider_error_code, provider_error_type)`` from an API error body."""
    body_map = as_str_mapping(body)
    if body_map is not None:
        raw_error = body_map.get('error')
        err_map = as_str_mapping(raw_error)
        if err_map is not None:
            msg = _non_empty_str(err_map.get('message')) or _non_empty_str(err_map.get('detail')) or default
            code = err_map.get('code')
            err_type = err_map.get('type')
            return (
                msg,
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


def resolve_secret(value: str | SecretStr | None, *, env_var: str) -> str | None:
    """Resolve a secret or configuration value from an explicit argument or environment variable."""
    if value is not None:
        return value.get_secret_value() if isinstance(value, SecretStr) else value
    env_value = os.getenv(env_var)
    if env_value is None or env_value == '':
        return None
    return env_value


_QUOTED_BEARER_RE = re.compile(r"""(?i)(['"]Bearer[ \t]+)([^'"\r\n]+)(['"])""")
_BEARER_TOKEN_RE = re.compile(r'(?i)(Bearer[ \t]+)([^\s\'",;)\]}]+)')


def redact_credentials(text: str) -> str:
    """Redact ``Bearer`` credential tokens from error text as defense-in-depth."""
    redacted = _QUOTED_BEARER_RE.sub(r'\1[REDACTED]\3', text)
    return _BEARER_TOKEN_RE.sub(r'\1[REDACTED]', redacted)


def validate_header_value(value: str, *, field_name: str) -> str:
    """Validate that a header value is non-empty printable ASCII without edge whitespace.

    Never includes the raw value in error messages so credentials cannot leak.
    """
    if not value or not value.strip():
        raise UserError(f'`{field_name}` must be a non-empty string.')
    if contains_control_chars(value):
        raise UserError(f'`{field_name}` contains invalid control characters or newlines.')
    if value != value.strip():
        raise UserError(f'`{field_name}` must not have leading or trailing whitespace.')
    if not value.isascii():
        raise UserError(f'`{field_name}` must contain only printable ASCII characters.')
    return value


def validate_http_base_url(url: str, *, field_name: str = 'base_url') -> str:
    """Validate that a base URL is a clean http(s) origin/path without credentials, query, or fragment."""
    if not url or not url.strip():
        raise UserError(f'`{field_name}` must be a non-empty http(s) URL.')
    if url != url.strip():
        raise UserError(f'`{field_name}` must not have leading or trailing whitespace.')
    if contains_control_chars(url):
        raise UserError(f'`{field_name}` contains invalid control characters.')
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.hostname:
        raise UserError(f'`{field_name}` must be a valid http:// or https:// URL with a hostname.')
    if parsed.username is not None or parsed.password is not None:
        raise UserError(f'`{field_name}` must not contain embedded userinfo credentials.')
    if parsed.query or parsed.fragment:
        raise UserError(f'`{field_name}` must not contain a query string or fragment.')
    return url.rstrip('/')


def validate_gmi_top_k(value: object) -> int:
    """Validate GMI Cloud's ``top_k`` parameter (integer in 1..128)."""
    if isinstance(value, bool) or not isinstance(value, int) or not (1 <= value <= 128):
        raise UserError('`gmi_top_k` must be an integer between 1 and 128.')
    return value


def validate_gmi_ignore_eos(value: object) -> bool:
    """Validate GMI Cloud's ``ignore_eos`` parameter (boolean)."""
    if not isinstance(value, bool):
        raise UserError('`gmi_ignore_eos` must be a boolean.')
    return value


def validate_context_length_behavior(value: object) -> ContextExceededBehavior:
    """Validate GMI Cloud's ``context_length_exceeded_behavior`` parameter."""
    match value:
        case 'truncate':
            return 'truncate'
        case 'error':
            return 'error'
        case _:
            raise UserError("`gmi_context_length_exceeded_behavior` must be 'truncate' or 'error'.")


def validate_router_mode(mode: object) -> GMIRouterMode:
    """Validate GMI Router's routing mode."""
    match mode:
        case 'cost':
            return 'cost'
        case 'balanced':
            return 'balanced'
        case 'quality':
            return 'quality'
        case _:
            raise UserError("`mode` must be one of 'cost', 'balanced', or 'quality'.")
