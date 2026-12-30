"""GMI Cloud Inference Engine chat model and settings for PydanticAI."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, cast

from pydantic_ai.exceptions import UserError
from pydantic_ai.models import ModelRequestParameters
from pydantic_ai.models.openai import OpenAIChatModel, OpenAIChatModelSettings
from pydantic_ai.profiles import ModelProfileSpec
from pydantic_ai.settings import ModelSettings

from ._config import (
    ContextExceededBehavior,
    validate_context_length_behavior,
    validate_gmi_ignore_eos,
    validate_gmi_top_k,
)
from .provider import GMICloudProvider


class GMICloudModelSettings(OpenAIChatModelSettings, total=False):
    """Typed model settings for GMI Cloud Chat Completions requests."""

    gmi_top_k: int
    """Limit token sampling to the top-k candidates (1..128)."""

    gmi_ignore_eos: bool
    """Continue generating past the end-of-sequence token when ``True``."""

    gmi_context_length_exceeded_behavior: ContextExceededBehavior
    """Server behavior when input exceeds context length: ``'truncate'`` (GMI default) or ``'error'``."""


class GMICloudModel(OpenAIChatModel):
    """PydanticAI chat model backed by the GMI Cloud Inference Engine.

    Wraps :class:`OpenAIChatModel` with automatic :class:`GMICloudProvider` defaults
    and forwards typed ``gmi_*`` settings into the request ``extra_body`` without
    mutating caller dictionaries or triggering unsupported-setting warnings.
    """

    def __init__(
        self,
        model_name: str,
        *,
        provider: GMICloudProvider | None = None,
        profile: ModelProfileSpec | None = None,
        settings: GMICloudModelSettings | ModelSettings | None = None,
    ) -> None:
        resolved_provider = provider if provider is not None else GMICloudProvider()
        super().__init__(
            model_name,
            provider=resolved_provider,
            profile=profile,
            settings=settings,
        )

    def prepare_request(
        self,
        model_settings: ModelSettings | None,
        model_request_parameters: ModelRequestParameters,
    ) -> tuple[ModelSettings | None, ModelRequestParameters]:
        prepared_settings, prepared_params = super().prepare_request(model_settings, model_request_parameters)
        if prepared_settings is None:
            return None, prepared_params

        raw_settings: dict[str, Any] = dict(prepared_settings)
        gmi_extra: dict[str, Any] = {}

        if 'gmi_top_k' in raw_settings:
            top_k = raw_settings.pop('gmi_top_k')
            if top_k is not None:
                gmi_extra['top_k'] = validate_gmi_top_k(top_k)

        if 'gmi_ignore_eos' in raw_settings:
            ignore_eos = raw_settings.pop('gmi_ignore_eos')
            if ignore_eos is not None:
                gmi_extra['ignore_eos'] = validate_gmi_ignore_eos(ignore_eos)

        if 'gmi_context_length_exceeded_behavior' in raw_settings:
            behavior = raw_settings.pop('gmi_context_length_exceeded_behavior')
            if behavior is not None:
                gmi_extra['context_length_exceeded_behavior'] = validate_context_length_behavior(behavior)

        if gmi_extra:
            existing_extra = raw_settings.get('extra_body')
            if existing_extra is None:
                merged_extra: dict[str, Any] = dict(gmi_extra)
            elif isinstance(existing_extra, Mapping):
                merged_extra = {**dict(cast(Mapping[str, Any], existing_extra)), **gmi_extra}
            else:
                raise UserError('`extra_body` must be a mapping when combined with `gmi_*` model settings.')
            raw_settings['extra_body'] = merged_extra

        # Cast back through ModelSettings TypedDict shape after stripping gmi_* keys
        updated_settings: ModelSettings = raw_settings  # type: ignore[assignment]
        return updated_settings, prepared_params
