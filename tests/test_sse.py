"""Unit tests for the pure incremental GMI Router SSE parser (``_sse.py``)."""

from __future__ import annotations

import json

from pydantic_ai_gmicloud._sse import (
    DoneEvent,
    RouterSSEEvent,
    RouterSSEParser,
    RoutingMetadataEvent,
    StreamErrorEvent,
    TextDeltaEvent,
)


def test_handles_utf8_multibyte_split_across_chunks_and_leading_bom() -> None:
    payload = json.dumps(
        {
            'model': 'Qwen/Qwen3.8-27B',
            'choices': [{'delta': {'content': 'Hello 🚀 世界'}, 'finish_reason': 'stop'}],
        },
        ensure_ascii=False,
    )
    raw = b'\xef\xbb\xbf' + f'data: {payload}\n\ndata: [DONE]\n\n'.encode()

    parser = RouterSSEParser(header_recommendation_id='rec-hdr-1')
    events: list[RouterSSEEvent] = []
    # Feed 2 bytes at a time so multi-byte UTF-8 sequences are split mid-codepoint.
    for i in range(0, len(raw), 2):
        events.extend(parser.feed(raw[i : i + 2]))
    events.extend(parser.finish())

    assert parser.saw_done is True
    text_events = [e for e in events if isinstance(e, TextDeltaEvent)]
    assert len(text_events) == 1
    assert text_events[0].content == 'Hello 🚀 世界'
    assert text_events[0].model == 'Qwen/Qwen3.8-27B'
    assert text_events[0].finish_reason == 'stop'
    assert any(isinstance(e, DoneEvent) for e in events)


def test_parses_flat_event_routing_metadata_shape() -> None:
    stream = (
        b': keepalive comment\r\n'
        b'data: {"choices":[{"delta":{"content":"Hi"},"finish_reason":null}]}\r\n\r\n'
        b'event: routing_metadata\r\n'
        b'data: {"selected_model":"deepseek-ai/DeepSeek-V3.2","task_type":"coding",'
        b'"selected_mode":"balanced","fallback_models":["Qwen/Qwen3.8-27B"],'
        b'"recommendation_id":"rec-body-123"}\r\n\r\n'
        b'data: [DONE]\r\n\r\n'
    )
    parser = RouterSSEParser(header_recommendation_id='rec-hdr-123')
    events = parser.feed(stream) + parser.finish()

    assert parser.saw_done is True
    meta_events = [e for e in events if isinstance(e, RoutingMetadataEvent)]
    assert len(meta_events) == 1
    meta = meta_events[0].metadata
    assert meta.selected_model == 'deepseek-ai/DeepSeek-V3.2'
    assert meta.task_type == 'coding'
    assert meta.selected_mode == 'balanced'
    assert meta.fallback_models == ('Qwen/Qwen3.8-27B',)
    assert meta.recommendation_id == 'rec-body-123'
    assert meta.header_recommendation_id == 'rec-hdr-123'


def test_parses_nested_routing_metadata_shape() -> None:
    stream = (
        b'data: {"routing_metadata":{"selected_model":"tencent/hy4-flash","task_type":"qa",'
        b'"selected_mode":"cost","fallback_models":[],"recommendation_id":"rec-nested-9"}}\n\n'
        b'data: [DONE]\n\n'
    )
    parser = RouterSSEParser()
    events = parser.feed(stream) + parser.finish()

    meta_events = [e for e in events if isinstance(e, RoutingMetadataEvent)]
    assert len(meta_events) == 1
    assert meta_events[0].metadata.selected_model == 'tencent/hy4-flash'
    assert meta_events[0].metadata.selected_mode == 'cost'
    assert meta_events[0].metadata.recommendation_id == 'rec-nested-9'


def test_shape1_routing_metadata_uses_top_level_model_fallback_and_split_crlf() -> None:
    chunks = [
        b'event: routing_metadata\r',
        b'\ndata: {"model":"Qwen/Qwen3.8-27B","task_type":"qa","selected_mode":"cost"}\r',
        b'\n\r',
        b'\ndata: [DONE]\r',
    ]
    parser = RouterSSEParser()
    events: list[RouterSSEEvent] = []
    for chunk in chunks:
        events.extend(parser.feed(chunk))
    events.extend(parser.finish())

    assert parser.saw_done is True
    meta_events = [e for e in events if isinstance(e, RoutingMetadataEvent)]
    assert len(meta_events) == 1
    assert meta_events[0].metadata.selected_model == 'Qwen/Qwen3.8-27B'
    assert meta_events[0].metadata.task_type == 'qa'


def test_parses_mid_stream_error_in_event_and_data_shapes() -> None:
    parser1 = RouterSSEParser()
    events1 = parser1.feed(b'event: error\ndata: {"error":{"message":"Upstream overloaded"}}\n\n')
    assert len(events1) == 1
    assert isinstance(events1[0], StreamErrorEvent)
    assert 'Upstream overloaded' in events1[0].message

    parser2 = RouterSSEParser()
    events2 = parser2.feed(b'data: {"error":"Provider timeout"}\n\n')
    assert len(events2) == 1
    assert isinstance(events2[0], StreamErrorEvent)
    assert 'Provider timeout' in events2[0].message


def test_detects_missing_done_sentinel() -> None:
    parser = RouterSSEParser()
    events = parser.feed(b'data: {"choices":[{"delta":{"content":"partial"}}]}\n\n') + parser.finish()
    assert parser.saw_done is False
    assert len(events) == 1
    assert isinstance(events[0], TextDeltaEvent)
    assert events[0].content == 'partial'
