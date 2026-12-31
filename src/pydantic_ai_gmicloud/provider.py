"""GMI Cloud Inference Engine provider for PydanticAI."""

from __future__ import annotations

from typing import ClassVar

import httpx2
from openai import APIConnectionError, APIStatusError, APITimeoutError, AsyncOpenAI
from pydantic import BaseModel, ConfigDict, SecretStr
from pydantic_ai.exceptions import (
    ModelConnectionError,
    ModelInvalidResponseError,
    ModelTimeoutError,
    UserError,
)
from pydantic_ai.profiles import ModelProfile
from pydantic_ai.providers import Provider, missing_api_key_error
from pydantic_ai.providers.openai_compatible import OpenAICompatibleProvider

from ._config import (
    DEFAULT_INFERENCE_BASE_URL,
    as_object_list,
    as_str_mapping,
    redact_credentials,
    resolve_secret,
    validate_header_value,
    validate_http_base_url,
)
from .exceptions import map_http_status_error


def _create_default_http_client() -> httpx2.AsyncClient:
    return httpx2.AsyncClient(
        timeout=httpx2.Timeout(600.0, connect=5.0),
        follow_redirects=False,
    )


class GMIModelInfo(BaseModel):
    """Typed model entry returned by ``GET /v1/models`` on GMI Cloud Inference Engine."""

    model_config = ConfigDict(frozen=True)

    id: str
    owned_by: str | None = None
    created: int | None = None


def _parse_model_list_payload(payload: object) -> list[GMIModelInfo]:
    """Decode a ``GET /v1/models`` JSON payload defensively into ``list[GMIModelInfo]``."""
    payload_map = as_str_mapping(payload)
    if payload_map is None:
        raise ModelInvalidResponseError(
            'gmicloud/models',
            'Expected a JSON object from GMI Cloud `/v1/models` endpoint.',
            body=payload,
        )
    items = as_object_list(payload_map.get('data'))
    if items is None:
        raise ModelInvalidResponseError(
            'gmicloud/models',
            'Expected a `data` list in GMI Cloud `/v1/models` response.',
            body=payload_map,
        )

    models: list[GMIModelInfo] = []
    for item in items:
        item_map = as_str_mapping(item)
        if item_map is None:
            raise ModelInvalidResponseError(
                'gmicloud/models',
                'Expected each model entry in `/v1/models` to be an object.',
                body=item,
            )
        raw_id = item_map.get('id')
        if not isinstance(raw_id, str) or not raw_id.strip():
            raise ModelInvalidResponseError(
                'gmicloud/models',
                'Model entry in `/v1/models` is missing a non-empty string `id`.',
                body=item_map,
            )
        raw_owned_by = item_map.get('owned_by')
        owned_by = raw_owned_by if isinstance(raw_owned_by, str) else None
        raw_created = item_map.get('created')
        created = raw_created if isinstance(raw_created, int) and not isinstance(raw_created, bool) else None
        models.append(GMIModelInfo(id=raw_id, owned_by=owned_by, created=created))
    return models


class GMICloudProvider(Provider[AsyncOpenAI]):
    """PydanticAI provider for the GMI Cloud Inference Engine API.

    Reads ``GMI_API_KEY`` (and optional ``GMI_ORGANIZATION_ID``) from the environment
    when not passed explicitly, validates credentials and base URL at construction,
    and delegates vendor-prefixed model profiles to PydanticAI's public
    ``OpenAICompatibleProvider.model_profile``.
    """

    credential_env_vars: ClassVar[tuple[str, ...]] = ('GMI_API_KEY',)
    DEFAULT_BASE_URL: ClassVar[str] = DEFAULT_INFERENCE_BASE_URL

    def __init__(
        self,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        organization_id: str | None = None,
        openai_client: AsyncOpenAI | None = None,
        http_client: httpx2.AsyncClient | None = None,
    ) -> None:
        if openai_client is not None:
            if any(param is not None for param in (api_key, base_url, organization_id, http_client)):
                raise UserError(
                    'Cannot provide `openai_client` alongside `api_key`, `base_url`, '
                    '`organization_id`, or `http_client`.'
                )
            self._client = openai_client
            return

        resolved_key = resolve_secret(api_key, env_var='GMI_API_KEY')
        if resolved_key is None:
            raise missing_api_key_error(
                'Set the `GMI_API_KEY` environment variable or pass `api_key` to '
                '`GMICloudProvider(...)` to use GMI Cloud.'
            )
        validated_key = validate_header_value(resolved_key, field_name='api_key')
        resolved_base_url = validate_http_base_url(
            self.DEFAULT_BASE_URL if base_url is None else base_url,
            field_name='base_url',
        )

        default_headers: dict[str, str] | None = None
        org_field = 'organization_id' if organization_id is not None else 'GMI_ORGANIZATION_ID'
        resolved_org = resolve_secret(organization_id, env_var='GMI_ORGANIZATION_ID')
        if resolved_org is not None:
            validated_org = validate_header_value(resolved_org, field_name=org_field)
            default_headers = {'X-Organization-ID': validated_org}

        if http_client is None:
            managed_client = _create_default_http_client()
            self._own_http_client = managed_client
            self._http_client_factory = _create_default_http_client
            effective_http_client = managed_client
        else:
            if default_headers is not None and http_client.follow_redirects:
                raise UserError(
                    '`http_client` with `follow_redirects=True` cannot be used with `organization_id` '
                    'because `X-Organization-ID` would be forwarded across cross-origin redirects.'
                )
            effective_http_client = http_client

        self._client = AsyncOpenAI(
            base_url=resolved_base_url,
            api_key=validated_key,
            http_client=effective_http_client,
            default_headers=default_headers,
        )

    def _set_http_client(self, http_client: httpx2.AsyncClient) -> None:  # type: ignore[override]
        self._client._client = http_client  # pyright: ignore[reportPrivateUsage]

    @property
    def name(self) -> str:
        return 'gmicloud'

    @property
    def base_url(self) -> str:
        return str(self._client.base_url)

    @property
    def client(self) -> AsyncOpenAI:
        return self._client

    @staticmethod
    def model_profile(model_name: str) -> ModelProfile | None:
        """Resolve vendor-prefixed model profiles via PydanticAI's public helper."""
        return OpenAICompatibleProvider.model_profile(model_name)

    async def list_models(self) -> list[GMIModelInfo]:
        """Fetch and validate the live model catalog from ``GET /v1/models``."""
        self._refresh_http_client()
        try:
            payload: object = await self._client.get('/models', cast_to=object)
        except APIStatusError as exc:
            headers = dict(exc.response.headers.items())
            raise map_http_status_error(
                exc.status_code,
                model_name='gmicloud/models',
                body=exc.body,
                headers=headers,
            ) from exc
        except APITimeoutError as exc:
            raise ModelTimeoutError(
                'gmicloud/models',
                f'Timed out listing models from GMI Cloud: {redact_credentials(str(exc))}',
            ) from exc
        except APIConnectionError as exc:
            raise ModelConnectionError(
                'gmicloud/models',
                f'Connection error listing models from GMI Cloud: {redact_credentials(str(exc))}',
            ) from exc
        except (ValueError, UnicodeDecodeError) as exc:
            raise ModelInvalidResponseError(
                'gmicloud/models',
                f'GMI Cloud `/v1/models` returned invalid JSON: {exc}',
            ) from exc

        return _parse_model_list_payload(payload)
