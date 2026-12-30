"""Standalone PydanticAI v2 provider, GMI Router model, and optional AgentBox toolset for GMI Cloud."""

from __future__ import annotations

from ._config import ContextExceededBehavior, GMIRouterMode
from .model import GMICloudModel, GMICloudModelSettings
from .provider import GMICloudProvider, GMIModelInfo
from .router import GMIRouterModel, GMIRouterStreamedResponse
from .router_types import (
    GMIRouterModelSettings,
    GMIRoutingMetadata,
    RecommendationId,
    extract_routing_metadata,
)

__version__ = '0.1.0'

__all__ = [
    'ContextExceededBehavior',
    'GMICloudModel',
    'GMICloudModelSettings',
    'GMICloudProvider',
    'GMIModelInfo',
    'GMIRouterMode',
    'GMIRouterModel',
    'GMIRouterModelSettings',
    'GMIRouterStreamedResponse',
    'GMIRoutingMetadata',
    'RecommendationId',
    '__version__',
    'extract_routing_metadata',
]
