"""Boundary validation and configuration helpers for ``pydantic-ai-gmicloud``."""

from __future__ import annotations

import os
from typing import Literal, TypeAlias
from urllib.parse import urlsplit

from pydantic import SecretStr
from pydantic_ai.exceptions import UserError

DEFAULT_INFERENCE_BASE_URL: str = 'https://api.gmi-serving.com/v1'
DEFAULT_ROUTER_BASE_URL: str = 'https://console.gmicloud.ai/api/v1/ie/recommendation'

ContextExceededBehavior: TypeAlias = Literal['truncate', 'error']
GMIRouterMode: TypeAlias = Literal['cost', 'balanced', 'quality']

_VALID_ROUTER_MODES: frozenset[str] = frozenset({'cost', 'balanced', 'quality'})
_VALID_CONTEXT_BEHAVIORS: frozenset[str] = frozenset({'truncate', 'error'})


def _contains_control_chars(value: str) -> bool:
    return any(ord(ch) < 32 or ord(ch) == 127 for ch in value)


def resolve_secret(value: str | SecretStr | None, *, env_var: str) -> str | None:
    """Resolve a secret from an explicit argument or environment variable."""
    if value is not None:
        return value.get_secret_value() if isinstance(value, SecretStr) else value
    env_value = os.getenv(env_var)
    if env_value is None or env_value == '':
        return None
    return env_value


def validate_header_value(value: str, *, field_name: str) -> str:
    """Validate that a header value is non-empty and free of control characters.

    Never includes the raw value in error messages so credentials cannot leak.
    """
    if not value or not value.strip():
        raise UserError(f'`{field_name}` must be a non-empty string.')
    if _contains_control_chars(value):
        raise UserError(f'`{field_name}` contains invalid control characters or newlines.')
    return value


def validate_http_base_url(url: str, *, field_name: str = 'base_url') -> str:
    """Validate that a base URL uses http or https with a host and no control chars."""
    if not url or not url.strip():
        raise UserError(f'`{field_name}` must be a non-empty http(s) URL.')
    if _contains_control_chars(url):
        raise UserError(f'`{field_name}` contains invalid control characters.')
    parsed = urlsplit(url)
    if parsed.scheme not in ('http', 'https') or not parsed.netloc:
        raise UserError(f'`{field_name}` must be a valid http:// or https:// URL with a hostname.')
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
    if not isinstance(value, str) or value not in _VALID_CONTEXT_BEHAVIORS:
        raise UserError("`gmi_context_length_exceeded_behavior` must be 'truncate' or 'error'.")
    if value == 'truncate':
        return 'truncate'
    return 'error'


def validate_router_mode(mode: object) -> GMIRouterMode:
    """Validate GMI Router's routing mode."""
    if not isinstance(mode, str) or mode not in _VALID_ROUTER_MODES:
        raise UserError("`mode` must be one of 'cost', 'balanced', or 'quality'.")
    if mode == 'cost':
        return 'cost'
    if mode == 'balanced':
        return 'balanced'
    return 'quality'
