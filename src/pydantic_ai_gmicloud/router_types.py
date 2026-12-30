"""Typed models and helpers for GMI Router (``/autoroute``) metadata and settings."""

from __future__ import annotations

from collections.abc import Mapping
from typing import Any, NewType, cast

from pydantic import BaseModel, ConfigDict
from pydantic_ai.messages import ModelResponse
from pydantic_ai.run import AgentRunResult
from pydantic_ai.settings import ModelSettings

from ._config import GMIRouterMode

RecommendationId = NewType('RecommendationId', str)


class GMIRouterModelSettings(ModelSettings, total=False):
    """Typed per-request settings for :class:`GMIRouterModel`."""

    gmi_router_mode: GMIRouterMode
    """Override the router's default routing mode (``'cost'``, ``'balanced'``, or ``'quality'``)."""


class GMIRoutingMetadata(BaseModel):
    """Structured routing attribution returned by GMI Router ``/autoroute``."""

    model_config = ConfigDict(frozen=True)

    selected_model: str | None = None
    task_type: str | None = None
    selected_mode: GMIRouterMode | None = None
    fallback_models: tuple[str, ...] = ()
    recommendation_id: str | None = None
    header_recommendation_id: str | None = None


def parse_routing_metadata(
    raw: Mapping[str, Any] | None,
    *,
    header_recommendation_id: str | None = None,
    fallback_model: str | None = None,
) -> GMIRoutingMetadata:
    """Decode raw routing metadata and response header into a frozen :class:`GMIRoutingMetadata`."""
    data: Mapping[str, Any] = raw if raw is not None else {}

    raw_selected = data.get('selected_model')
    selected_model = (
        raw_selected.strip()
        if isinstance(raw_selected, str) and raw_selected.strip()
        else (fallback_model.strip() if isinstance(fallback_model, str) and fallback_model.strip() else None)
    )

    raw_task = data.get('task_type')
    task_type = raw_task.strip() if isinstance(raw_task, str) and raw_task.strip() else None

    raw_mode = data.get('selected_mode')
    selected_mode: GMIRouterMode | None = None
    if raw_mode == 'cost':
        selected_mode = 'cost'
    elif raw_mode == 'balanced':
        selected_mode = 'balanced'
    elif raw_mode == 'quality':
        selected_mode = 'quality'

    raw_fallbacks = data.get('fallback_models')
    fallback_models: tuple[str, ...] = ()
    if isinstance(raw_fallbacks, (list, tuple)):
        items = cast(list[object] | tuple[object, ...], raw_fallbacks)
        fallback_models = tuple(item.strip() for item in items if isinstance(item, str) and item.strip())

    raw_rec_id = data.get('recommendation_id')
    body_rec_id = raw_rec_id.strip() if isinstance(raw_rec_id, str) and raw_rec_id.strip() else None
    clean_header_id = (
        header_recommendation_id.strip()
        if isinstance(header_recommendation_id, str) and header_recommendation_id.strip()
        else None
    )

    return GMIRoutingMetadata(
        selected_model=selected_model,
        task_type=task_type,
        selected_mode=selected_mode,
        fallback_models=fallback_models,
        recommendation_id=body_rec_id or clean_header_id,
        header_recommendation_id=clean_header_id,
    )


def extract_routing_metadata(
    target: ModelResponse | AgentRunResult[Any],
) -> GMIRoutingMetadata | None:
    """Extract typed :class:`GMIRoutingMetadata` from a ``ModelResponse`` or ``AgentRunResult``."""
    response: ModelResponse | None
    if isinstance(target, AgentRunResult):
        response = next(
            (msg for msg in reversed(target.all_messages()) if isinstance(msg, ModelResponse)),
            None,
        )
    else:
        response = target

    if response is None or not response.provider_details:
        return None

    raw = response.provider_details.get('gmi_router')
    if isinstance(raw, GMIRoutingMetadata):
        return raw
    if isinstance(raw, Mapping):
        return GMIRoutingMetadata.model_validate(cast(Mapping[str, Any], raw))
    return None
