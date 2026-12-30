"""Pure incremental UTF-8 Server-Sent Events (SSE) parser for GMI Router streams."""

from __future__ import annotations

import codecs
import json
from collections.abc import Mapping
from dataclasses import dataclass
from typing import Any, Literal, TypeAlias, cast

from .exceptions import extract_error_message
from .router_types import GMIRoutingMetadata, parse_routing_metadata


@dataclass(frozen=True)
class TextDeltaEvent:
    """A text content, finish_reason, or usage chunk from a proxied OpenAI-style delta."""

    content: str
    model: str | None = None
    finish_reason: str | None = None
    usage: Mapping[str, Any] | None = None
    kind: Literal['text_delta'] = 'text_delta'


@dataclass(frozen=True)
class RoutingMetadataEvent:
    """GMI Router routing attribution event emitted before ``[DONE]``."""

    metadata: GMIRoutingMetadata
    kind: Literal['routing_metadata'] = 'routing_metadata'


@dataclass(frozen=True)
class StreamErrorEvent:
    """Mid-stream error event emitted by GMI Router when upstream generation fails."""

    message: str
    body: object | None = None
    kind: Literal['error'] = 'error'


@dataclass(frozen=True)
class DoneEvent:
    """Terminal ``data: [DONE]`` sentinel."""

    kind: Literal['done'] = 'done'


RouterSSEEvent: TypeAlias = TextDeltaEvent | RoutingMetadataEvent | StreamErrorEvent | DoneEvent


class RouterSSEParser:
    """Incremental UTF-8 SSE parser supporting all documented GMI Router wire shapes.

    Handles:
    - Multi-byte UTF-8 characters split across arbitrary byte chunks.
    - Leading UTF-8 BOM stripping.
    - ``\\r\\n``, ``\\n``, and ``\\r`` line endings.
    - Both flat ``event: routing_metadata`` payloads and nested ``{"routing_metadata": {...}}`` payloads.
    - Mid-stream ``event: error`` and ``{"error": ...}`` payloads.
    - Terminal ``data: [DONE]`` detection via :attr:`saw_done`.
    """

    def __init__(self, *, header_recommendation_id: str | None = None) -> None:
        self._decoder = codecs.getincrementaldecoder('utf-8')(errors='strict')
        self._header_recommendation_id = header_recommendation_id
        self._started = False
        self._line_buffer = ''
        self._pending_cr = False
        self._event_name: str | None = None
        self._data_lines: list[str] = []
        self._saw_done = False

    @property
    def saw_done(self) -> bool:
        """Whether the stream emitted the terminal ``data: [DONE]`` sentinel."""
        return self._saw_done

    def feed(self, chunk: bytes) -> list[RouterSSEEvent]:
        """Feed raw bytes from the HTTP stream and return all parsed SSE events."""
        if not chunk:
            return []
        text = self._decoder.decode(chunk, final=False)
        return self._consume_text(text)

    def finish(self) -> list[RouterSSEEvent]:
        """Flush decoder state and dispatch any buffered trailing event at EOF."""
        events: list[RouterSSEEvent] = []
        tail = self._decoder.decode(b'', final=True)
        if tail:
            events.extend(self._consume_text(tail))
        if self._pending_cr:
            self._pending_cr = False
            events.extend(self._process_line(self._line_buffer))
            self._line_buffer = ''
        if self._line_buffer:
            events.extend(self._process_line(self._line_buffer))
            self._line_buffer = ''
        events.extend(self._dispatch_event())
        return events

    def _consume_text(self, text: str) -> list[RouterSSEEvent]:
        if not text:
            return []
        if not self._started:
            self._started = True
            if text.startswith('\ufeff'):
                text = text[1:]

        events: list[RouterSSEEvent] = []
        idx = 0
        length = len(text)
        while idx < length:
            ch = text[idx]
            if self._pending_cr:
                self._pending_cr = False
                if ch == '\n':
                    idx += 1
                    continue
            if ch == '\n':
                events.extend(self._process_line(self._line_buffer))
                self._line_buffer = ''
            elif ch == '\r':
                events.extend(self._process_line(self._line_buffer))
                self._line_buffer = ''
                self._pending_cr = True
            else:
                self._line_buffer += ch
            idx += 1
        return events

    def _process_line(self, line: str) -> list[RouterSSEEvent]:
        if line == '':
            return self._dispatch_event()
        if line.startswith(':'):
            return []

        if ':' in line:
            field, value = line.split(':', 1)
            if value.startswith(' '):
                value = value[1:]
        else:
            field, value = line, ''

        if field == 'event':
            self._event_name = value
        elif field == 'data':
            self._data_lines.append(value)
        return []

    def _dispatch_event(self) -> list[RouterSSEEvent]:
        if not self._data_lines and self._event_name is None:
            return []

        event_name = self._event_name
        data = '\n'.join(self._data_lines)
        self._event_name = None
        self._data_lines = []

        if not data:
            return []

        if data.strip() == '[DONE]':
            self._saw_done = True
            return [DoneEvent()]

        parsed: object
        try:
            parsed = json.loads(data)
        except json.JSONDecodeError:
            if event_name == 'error':
                return [StreamErrorEvent(message=data.strip() or 'Stream error from GMI Router.', body=data)]
            return [
                StreamErrorEvent(
                    message=f'Malformed JSON in GMI Router SSE stream: {data[:200]}',
                    body=data,
                )
            ]

        if event_name == 'error':
            message, _, _ = extract_error_message(parsed, default='GMI Router emitted a mid-stream error.')
            return [StreamErrorEvent(message=message, body=parsed)]

        if not isinstance(parsed, Mapping):
            return [
                StreamErrorEvent(
                    message='Expected a JSON object in GMI Router SSE data payload.',
                    body=parsed,
                )
            ]

        parsed_map = cast(Mapping[str, Any], parsed)

        if 'error' in parsed_map and parsed_map['error'] is not None:
            message, _, _ = extract_error_message(parsed_map, default='GMI Router emitted a mid-stream error.')
            return [StreamErrorEvent(message=message, body=parsed_map)]

        events: list[RouterSSEEvent] = []

        # Shape 1: event: routing_metadata with flat OR nested metadata payload
        if event_name == 'routing_metadata':
            nested = parsed_map.get('routing_metadata')
            meta_dict = cast(Mapping[str, Any], nested) if isinstance(nested, Mapping) else parsed_map
            metadata = parse_routing_metadata(
                meta_dict,
                header_recommendation_id=self._header_recommendation_id,
            )
            events.append(RoutingMetadataEvent(metadata=metadata))
            return events

        # Shape 2: nested routing_metadata key inside a data payload (with or without choices)
        nested_meta = parsed_map.get('routing_metadata')
        if isinstance(nested_meta, Mapping):
            raw_model = parsed_map.get('model')
            metadata = parse_routing_metadata(
                cast(Mapping[str, Any], nested_meta),
                header_recommendation_id=self._header_recommendation_id,
                fallback_model=raw_model if isinstance(raw_model, str) else None,
            )
            events.append(RoutingMetadataEvent(metadata=metadata))

        raw_model = parsed_map.get('model')
        model_str = raw_model if isinstance(raw_model, str) and raw_model.strip() else None
        raw_usage = parsed_map.get('usage')
        usage_map = cast(Mapping[str, Any], raw_usage) if isinstance(raw_usage, Mapping) else None

        raw_choices = parsed_map.get('choices')
        if isinstance(raw_choices, list) and raw_choices:
            choices_list = cast(list[object], raw_choices)
            first_choice = choices_list[0]
            if isinstance(first_choice, Mapping):
                choice_map = cast(Mapping[str, Any], first_choice)
                delta = choice_map.get('delta')
                content = ''
                if isinstance(delta, Mapping):
                    delta_map = cast(Mapping[str, Any], delta)
                    raw_content = delta_map.get('content')
                    if isinstance(raw_content, str):
                        content = raw_content
                raw_finish = choice_map.get('finish_reason')
                finish_reason = raw_finish if isinstance(raw_finish, str) else None
                if content or finish_reason is not None or usage_map is not None:
                    events.append(
                        TextDeltaEvent(
                            content=content,
                            model=model_str,
                            finish_reason=finish_reason,
                            usage=usage_map,
                        )
                    )
        elif usage_map is not None:
            events.append(TextDeltaEvent(content='', model=model_str, usage=usage_map))

        return events
