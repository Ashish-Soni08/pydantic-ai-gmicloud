"""Native PydanticAI ``Model`` implementation for GMI Router (``POST /autoroute``)."""

from __future__ import annotations

import asyncio
import contextlib
import functools
from collections.abc import AsyncGenerator, AsyncIterator, Mapping, Sequence
from contextlib import asynccontextmanager
from dataclasses import dataclass, field
from datetime import UTC, datetime
from types import TracebackType
from typing import Any, ClassVar, NoReturn, Self

import anyio
import httpx2
from pydantic import SecretStr
from pydantic_ai import RunContext
from pydantic_ai.exceptions import (
    ModelAPIError,
    ModelEmptyResponseError,
    ModelFeatureUnsupportedError,
    ModelInvalidResponseError,
    UserError,
)
from pydantic_ai.messages import (
    FinishReason,
    ModelMessage,
    ModelRequest,
    ModelResponse,
    ModelResponseStreamEvent,
    RetryFeedbackPart,
    SystemPromptPart,
    TextPart,
    UserPromptPart,
)
from pydantic_ai.models import Model, ModelRequestParameters, StreamedResponse
from pydantic_ai.profiles import ModelProfile, ModelProfileSpec
from pydantic_ai.providers import missing_api_key_error
from pydantic_ai.settings import ModelSettings
from pydantic_ai.usage import RequestUsage

from ._config import (
    DEFAULT_ROUTER_BASE_URL,
    GMIRouterMode,
    as_str_mapping,
    resolve_secret,
    validate_header_value,
    validate_http_base_url,
    validate_router_mode,
)
from ._sse import DoneEvent, RouterSSEParser, RoutingMetadataEvent, StreamErrorEvent, TextDeltaEvent
from .exceptions import map_http_status_error, map_transport_error
from .router_types import GMIRouterModelSettings, GMIRoutingMetadata, parse_routing_metadata

_FINISH_REASON_MAP: dict[str, FinishReason] = {
    'stop': 'stop',
    'length': 'length',
    'content_filter': 'content_filter',
    'tool_calls': 'tool_call',
    'function_call': 'tool_call',
}


def _now_utc() -> datetime:
    return datetime.now(UTC)


def _map_finish_reason(raw: str | None) -> FinishReason | None:
    if raw is None:
        return None
    return _FINISH_REASON_MAP.get(raw)


def _parse_usage(raw: Mapping[str, Any] | None) -> tuple[RequestUsage, bool]:
    """Convert an optional OpenAI-style ``usage`` object into ``(RequestUsage, reported)``."""
    if not raw:
        return RequestUsage(), False
    prompt = raw.get('prompt_tokens')
    completion = raw.get('completion_tokens')
    input_tokens = prompt if isinstance(prompt, int) and not isinstance(prompt, bool) else 0
    output_tokens = completion if isinstance(completion, int) and not isinstance(completion, bool) else 0
    reported = any(
        isinstance(raw.get(k), int) and not isinstance(raw.get(k), bool)
        for k in ('prompt_tokens', 'completion_tokens', 'total_tokens')
    )
    return RequestUsage(input_tokens=input_tokens, output_tokens=output_tokens), reported


def _extract_user_content(content: str | Sequence[Any], *, model_name: str) -> str:
    if isinstance(content, str):
        return content
    text_chunks: list[str] = []
    for item in content:
        if isinstance(item, str):
            text_chunks.append(item)
        else:
            raise ModelFeatureUnsupportedError(
                model_name,
                'multimodal_input',
                'GMI Router (/autoroute) only supports text prompts; '
                f'unsupported user content item of type {type(item).__name__!r}.',
            )
    return '\n'.join(text_chunks)


def _build_wire_messages(
    messages: Sequence[ModelMessage],
    instruction_texts: Sequence[str],
    *,
    model_name: str,
) -> list[dict[str, str]]:
    """Translate PydanticAI message history into GMI Router ``messages`` payloads."""
    wire: list[dict[str, str]] = [{'role': 'system', 'content': text} for text in instruction_texts if text]

    for message in messages:
        if isinstance(message, ModelRequest):
            for req_part in message.parts:
                match req_part:
                    case SystemPromptPart(content=content):
                        if content:
                            wire.append({'role': 'system', 'content': content})
                    case UserPromptPart(content=content):
                        text = _extract_user_content(content, model_name=model_name)
                        wire.append({'role': 'user', 'content': text})
                    case RetryFeedbackPart():
                        wire.append({'role': 'user', 'content': req_part.model_response()})
                    case _:
                        raise ModelFeatureUnsupportedError(
                            model_name,
                            'message_part',
                            f'GMI Router (/autoroute) does not support request part type {type(req_part).__name__!r}.',
                        )
        else:
            text_parts: list[str] = []
            for resp_part in message.parts:
                if isinstance(resp_part, TextPart):
                    if resp_part.content:
                        text_parts.append(resp_part.content)
                else:
                    raise ModelFeatureUnsupportedError(
                        model_name,
                        'message_part',
                        'GMI Router (/autoroute) does not support response part type '
                        f'{type(resp_part).__name__!r} in history.',
                    )
            if text_parts:
                wire.append({'role': 'assistant', 'content': '\n'.join(text_parts)})

    if not any(msg['role'] == 'user' for msg in wire):
        raise UserError('GMI Router (/autoroute) requires at least one user message.')

    return wire


def _decode_error_body(response: httpx2.Response) -> object:
    try:
        parsed: object = response.json()
        return parsed
    except (ValueError, UnicodeDecodeError):
        return response.text


@dataclass
class GMIRouterStreamedResponse(StreamedResponse):
    """Streaming response adapter for GMI Router ``/autoroute`` SSE streams."""

    _response: httpx2.Response
    _default_model_name: str
    _provider_url: str
    _header_recommendation_id: str | None
    _timestamp: datetime = field(default_factory=_now_utc)
    _usage_received: bool | None = field(default=False, init=False)
    _selected_model: str | None = field(default=None, init=False)
    _routing_metadata: GMIRoutingMetadata | None = field(default=None, init=False)

    def __post_init__(self) -> None:
        if self._header_recommendation_id:
            self.provider_response_id = self._header_recommendation_id
            initial = parse_routing_metadata(None, header_recommendation_id=self._header_recommendation_id)
            self._routing_metadata = initial
            self.provider_details = {'gmi_router': initial.model_dump()}

    async def close_stream(self) -> None:
        await self._response.aclose()

    async def _get_event_iterator(self) -> AsyncIterator[ModelResponseStreamEvent]:
        parser = RouterSSEParser(header_recommendation_id=self._header_recommendation_id)
        try:
            done = False
            async for chunk in self._response.aiter_bytes():
                for sse_event in parser.feed(chunk):
                    for model_event in self._handle_sse_event(sse_event):
                        yield model_event
                    if isinstance(sse_event, DoneEvent):
                        done = True
                        break
                if done:
                    break
            if not done:
                for sse_event in parser.finish():
                    for model_event in self._handle_sse_event(sse_event):
                        yield model_event
                    if isinstance(sse_event, DoneEvent):
                        break
        except ModelAPIError:
            raise
        except httpx2.HTTPError as exc:
            raise map_transport_error(
                exc,
                model_name=self.model_name,
                recommendation_id=self.provider_response_id,
                in_stream=True,
            ) from exc
        except UnicodeDecodeError as exc:
            self.state = 'incomplete'
            raise ModelInvalidResponseError(
                self.model_name,
                f'Invalid UTF-8 byte sequence in GMI Router SSE stream: {exc}',
            ) from exc

        suffix = f' (recommendation_id={self.provider_response_id})' if self.provider_response_id else ''
        if not parser.saw_done and not self.cancelled:
            self.state = 'incomplete'
            raise ModelInvalidResponseError(
                self.model_name,
                f'GMI Router SSE stream closed unexpectedly before [DONE]{suffix}.',
            )
        if parser.saw_done and not self.cancelled and not self._parts_manager.get_parts():
            raise ModelEmptyResponseError(
                self.model_name,
                f'GMI Router returned an empty assistant message{suffix}.',
            )

    def _handle_sse_event(
        self,
        sse_event: TextDeltaEvent | RoutingMetadataEvent | StreamErrorEvent | DoneEvent,
    ) -> list[ModelResponseStreamEvent]:
        if isinstance(sse_event, TextDeltaEvent):
            if sse_event.model and self._selected_model is None:
                self._selected_model = sse_event.model
            if sse_event.finish_reason is not None:
                self.finish_reason = _map_finish_reason(sse_event.finish_reason)
            if sse_event.usage is not None:
                usage, reported = _parse_usage(sse_event.usage)
                self._add_usage(usage, reported=reported, cumulative=True)
            if sse_event.content:
                return list(
                    self._parts_manager.handle_text_delta(
                        vendor_part_id='content',
                        content=sse_event.content,
                        provider_name=self.provider_name,
                    )
                )
            return []

        if isinstance(sse_event, RoutingMetadataEvent):
            meta = sse_event.metadata
            if meta.selected_model:
                self._selected_model = meta.selected_model
            elif self._selected_model is not None:
                meta = meta.model_copy(update={'selected_model': self._selected_model})
            self._routing_metadata = meta
            if meta.recommendation_id:
                self.provider_response_id = meta.recommendation_id
            self.provider_details = {'gmi_router': meta.model_dump()}
            return []

        if isinstance(sse_event, StreamErrorEvent):
            self.state = 'incomplete'
            rec_id = self.provider_response_id
            message = f'{sse_event.message} (recommendation_id={rec_id})' if rec_id else sse_event.message
            raise ModelAPIError(
                self.model_name,
                message,
                body=sse_event.body,
                in_stream=True,
            )

        return []

    @property
    def model_name(self) -> str:
        return self._selected_model or self._default_model_name

    @property
    def provider_name(self) -> str | None:
        return 'gmi-router'

    @property
    def provider_url(self) -> str | None:
        return self._provider_url

    @property
    def timestamp(self) -> datetime:
        return self._timestamp


class GMIRouterModel(Model):
    """Native PydanticAI ``Model`` wrapping GMI Router's ``POST /autoroute`` endpoint.

    Supports ``cost``, ``balanced``, and ``quality`` routing modes, streaming SSE and
    non-streaming JSON responses, prompted structured outputs (``output_type=MyModel``),
    and typed :class:`GMIRoutingMetadata` attribution on every response.

    GMI Router's ``/autoroute`` endpoint ignores unknown request fields and does not
    accept tool definitions; attaching tools raises :class:`ModelFeatureUnsupportedError`
    before any network request is made.
    """

    DEFAULT_BASE_URL: ClassVar[str] = DEFAULT_ROUTER_BASE_URL
    unsupported_settings = frozenset(
        {
            # PydanticAI GUARANTEE_SETTINGS (emits UnsupportedSettingWarning when passed)
            'timeout',
            'max_retries',
            'stop_sequences',
            'parallel_tool_calls',
            'extra_headers',
            'extra_body',
            # Sampling & provider parameters ignored by /autoroute
            'temperature',
            'max_tokens',
            'top_p',
            'top_k',
            'seed',
            'presence_penalty',
            'frequency_penalty',
            'logit_bias',
            'citations',
        }
    )

    def __init__(
        self,
        mode: GMIRouterMode = 'balanced',
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        http_client: httpx2.AsyncClient | None = None,
        connect_timeout: float = 10.0,
        read_timeout: float = 120.0,
        settings: GMIRouterModelSettings | ModelSettings | None = None,
        profile: ModelProfileSpec | None = None,
    ) -> None:
        self._mode: GMIRouterMode = validate_router_mode(mode)

        resolved_key = resolve_secret(api_key, env_var='GMI_API_KEY')
        if resolved_key is None:
            raise missing_api_key_error(
                'Set the `GMI_API_KEY` environment variable or pass `api_key` to '
                '`GMIRouterModel(...)` to use GMI Router.'
            )
        self._api_key = validate_header_value(resolved_key, field_name='api_key')
        self._base_url = validate_http_base_url(
            self.DEFAULT_BASE_URL if base_url is None else base_url,
            field_name='base_url',
        )

        if connect_timeout <= 0:
            raise UserError('`connect_timeout` must be greater than 0.')
        if read_timeout <= 0:
            raise UserError('`read_timeout` must be greater than 0.')
        self._connect_timeout = connect_timeout
        self._read_timeout = read_timeout

        self._external_http_client = http_client
        self._own_http_client: httpx2.AsyncClient | None = None
        self._own_client_loop: asyncio.AbstractEventLoop | None = None
        self._entered_count = 0

        super().__init__(settings=settings, profile=profile)

    @functools.cached_property
    def _enter_lock(self) -> anyio.Lock:
        return anyio.Lock()

    def _create_http_client(self) -> httpx2.AsyncClient:
        return httpx2.AsyncClient(
            timeout=httpx2.Timeout(self._read_timeout, connect=self._connect_timeout),
            follow_redirects=False,
        )

    def _moved_to_another_event_loop(self) -> bool:
        try:
            loop = asyncio.get_running_loop()
        except RuntimeError:
            return False
        previous_loop, self._own_client_loop = self._own_client_loop, loop
        return previous_loop is not None and previous_loop is not loop and not previous_loop.is_running()

    def _refresh_http_client(self) -> None:
        if self._external_http_client is not None or self._entered_count > 0:
            return
        if self._own_http_client is None:
            return
        if self._moved_to_another_event_loop() or self._own_http_client.is_closed:
            self._own_http_client = self._create_http_client()

    def _get_http_client(self) -> httpx2.AsyncClient:
        if self._external_http_client is not None:
            return self._external_http_client
        self._refresh_http_client()
        if self._own_http_client is None:
            self._own_http_client = self._create_http_client()
            self._moved_to_another_event_loop()
        return self._own_http_client

    async def __aenter__(self) -> Self:
        async with self._enter_lock:
            self._refresh_http_client()
            self._entered_count += 1
        return self

    async def __aexit__(
        self,
        exc_type: type[BaseException] | None,
        exc_val: BaseException | None,
        exc_tb: TracebackType | None,
    ) -> bool | None:
        with anyio.CancelScope(shield=True):
            async with self._enter_lock:
                if self._entered_count == 0:
                    return None
                self._entered_count -= 1
                if self._entered_count == 0 and self._own_http_client is not None:
                    client, self._own_http_client = self._own_http_client, None
                    self._own_client_loop = None
                    await client.aclose()
        return None

    @property
    def model_name(self) -> str:
        return f'gmi-router/{self._mode}'

    @property
    def system(self) -> str:
        return 'gmi-router'

    @property
    def base_url(self) -> str:
        return self._base_url

    def _provider_model_profile(self) -> ModelProfile:
        return ModelProfile(
            supports_tools=False,
            supports_json_schema_output=False,
            supports_json_object_output=False,
            default_structured_output_mode='prompted',
            supports_text_output=True,
        )

    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        if (
            model_request_parameters.function_tools
            or model_request_parameters.native_tools
            or (model_request_parameters.output_mode == 'tool' and model_request_parameters.output_tools)
        ):
            raise ModelFeatureUnsupportedError(
                self.model_name,
                'tools',
                'GMI Router (/autoroute) does not support tool calling because unknown request '
                'fields are ignored by the endpoint. Use `GMICloudModel` for tool-calling agents.',
            )
        return super().prepare_request(model_settings, model_request_parameters)

    def _prepare_autoroute_payload(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        *,
        stream: bool,
    ) -> tuple[dict[str, Any], GMIRouterMode, ModelRequestParameters]:
        prepared_settings, prepared_params = self.prepare_request(model_settings, model_request_parameters)

        effective_mode: GMIRouterMode = self._mode
        if prepared_settings is not None:
            raw_mode = prepared_settings.get('gmi_router_mode')
            if raw_mode is not None:
                effective_mode = validate_router_mode(raw_mode)

        instruction_parts = self._get_instruction_parts(messages, prepared_params) or []
        instruction_texts = [part.content for part in instruction_parts if part.content]
        wire_messages = _build_wire_messages(messages, instruction_texts, model_name=self.model_name)

        payload: dict[str, Any] = {
            'messages': wire_messages,
            'mode': effective_mode,
            'stream': stream,
        }
        return payload, effective_mode, prepared_params

    def _build_headers(self, *, accept: str) -> dict[str, str]:
        return {
            'Authorization': f'Bearer {self._api_key}',
            'Content-Type': 'application/json',
            'Accept': accept,
        }

    @staticmethod
    def _raise_for_http_error(
        response: httpx2.Response,
        *,
        model_name: str,
        recommendation_id: str | None,
    ) -> NoReturn:
        raise map_http_status_error(
            response.status_code,
            model_name=model_name,
            body=_decode_error_body(response),
            headers=dict(response.headers.items()),
            recommendation_id=recommendation_id,
        )

    async def request(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> ModelResponse:
        payload, effective_mode, _ = self._prepare_autoroute_payload(
            messages,
            model_settings,
            model_request_parameters,
            stream=False,
        )
        url = f'{self._base_url}/autoroute'
        client = self._get_http_client()
        request_model_name = f'gmi-router/{effective_mode}'

        try:
            response = await client.post(
                url,
                headers=self._build_headers(accept='application/json'),
                json=payload,
                follow_redirects=False,
            )
        except httpx2.HTTPError as exc:
            raise map_transport_error(exc, model_name=request_model_name) from exc

        header_rec_id = response.headers.get('x-recommendation-id')
        if not (200 <= response.status_code < 300):
            self._raise_for_http_error(
                response,
                model_name=request_model_name,
                recommendation_id=header_rec_id,
            )

        try:
            raw_json: object = response.json()
        except (ValueError, UnicodeDecodeError) as exc:
            raise ModelInvalidResponseError(
                request_model_name,
                f'GMI Router returned invalid JSON: {exc}',
                body=response.text,
            ) from exc

        body_map = as_str_mapping(raw_json)
        if body_map is None:
            raise ModelInvalidResponseError(
                request_model_name,
                'Expected a JSON object from GMI Router `/autoroute`.',
                body=raw_json,
            )

        raw_model = body_map.get('model')
        fallback_model = raw_model if isinstance(raw_model, str) else None
        metadata = parse_routing_metadata(
            as_str_mapping(body_map.get('routing_metadata')),
            header_recommendation_id=header_rec_id,
            fallback_model=fallback_model,
        )
        effective_model_name = metadata.selected_model or request_model_name

        message_map = as_str_mapping(body_map.get('message'))
        if message_map is None:
            raise ModelInvalidResponseError(
                effective_model_name,
                'GMI Router response is missing a `message` object.',
                body=body_map,
            )

        raw_content = message_map.get('content')
        if not isinstance(raw_content, str) or not raw_content:
            raise ModelEmptyResponseError(
                effective_model_name,
                'GMI Router returned an empty assistant message.',
                body=body_map,
            )

        usage, reported = _parse_usage(as_str_mapping(body_map.get('usage')))
        if not reported:
            usage = RequestUsage(unmeasured_requests=1)
        raw_finish = body_map.get('finish_reason')
        finish_reason = _map_finish_reason(raw_finish if isinstance(raw_finish, str) else None)

        return ModelResponse(
            parts=[TextPart(content=raw_content, provider_name='gmi-router')],
            usage=usage,
            model_name=effective_model_name,
            timestamp=_now_utc(),
            provider_name='gmi-router',
            provider_url=self._base_url,
            provider_details={'gmi_router': metadata.model_dump()},
            provider_response_id=metadata.recommendation_id,
            finish_reason=finish_reason,
        )

    @asynccontextmanager
    async def request_stream(
        self,
        messages: list[ModelMessage],
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
        run_context: RunContext[Any] | None = None,
    ) -> AsyncGenerator[StreamedResponse]:
        payload, effective_mode, prepared_params = self._prepare_autoroute_payload(
            messages,
            model_settings,
            model_request_parameters,
            stream=True,
        )
        url = f'{self._base_url}/autoroute'
        client = self._get_http_client()
        request_model_name = f'gmi-router/{effective_mode}'

        async with contextlib.AsyncExitStack() as stack:
            try:
                response = await stack.enter_async_context(
                    client.stream(
                        'POST',
                        url,
                        headers=self._build_headers(accept='text/event-stream'),
                        json=payload,
                        follow_redirects=False,
                    )
                )
                header_rec_id = response.headers.get('x-recommendation-id')
                if not (200 <= response.status_code < 300):
                    await response.aread()
                    self._raise_for_http_error(
                        response,
                        model_name=request_model_name,
                        recommendation_id=header_rec_id,
                    )
            except ModelAPIError:
                raise
            except httpx2.HTTPError as exc:
                raise map_transport_error(exc, model_name=request_model_name, in_stream=False) from exc

            yield GMIRouterStreamedResponse(
                model_request_parameters=prepared_params,
                _response=response,
                _default_model_name=request_model_name,
                _provider_url=self._base_url,
                _header_recommendation_id=header_rec_id,
            )
