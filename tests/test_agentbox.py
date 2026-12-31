"""Behavioral offline tests for optional ``AgentBoxToolset``."""

from __future__ import annotations

import json
import sys
import traceback
from collections.abc import Mapping
from typing import Any, cast

import anyio
import anyio.lowlevel
import httpx2
import pytest
from pydantic import ValidationError
from pydantic_ai import Agent, DeferredToolRequests, RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.models.test import TestModel
from pydantic_ai.usage import RunUsage

from pydantic_ai_gmicloud import GMICloudModel, GMICloudProvider
from pydantic_ai_gmicloud.agentbox import (
    AgentBoxToolset,
    CommandResult,
    EgressPolicy,
    ExistingSandboxSource,
    FileReadResult,
    FileWriteResult,
    SandboxPath,
    SandboxSource,
    SnapshotResult,
    SnapshotSource,
    TemplateSource,
    _GMISandboxSession,  # pyright: ignore[reportPrivateUsage]
    _open_sdk_session,  # pyright: ignore[reportPrivateUsage]
    truncate_text,
    validate_sandbox_path,
)

from .conftest import TEST_API_KEY, json_response, make_mock_client


class FakeSandboxSession:
    """In-memory ``SandboxSessionProtocol`` implementation for behavioral testing."""

    def __init__(
        self,
        sandbox_id: str = 'sbx-fake-1',
        *,
        stdout_override: str | None = None,
        fail_delete: bool = False,
        read_error: Exception | None = None,
    ) -> None:
        self._sandbox_id = sandbox_id
        self.stdout_override = stdout_override
        self.fail_delete = fail_delete
        self.read_error = read_error
        self.files: dict[str, bytes] = {}
        self.commands_run: list[tuple[str, str | None, int]] = []
        self.delete_calls = 0
        self.deleted = False
        self.closed = False

    @property
    def sandbox_id(self) -> str:
        return self._sandbox_id

    async def run_command(
        self,
        command: str,
        *,
        cwd: SandboxPath | None = None,
        timeout_seconds: int = 25,
    ) -> CommandResult:
        self.commands_run.append((command, str(cwd) if cwd is not None else None, timeout_seconds))
        stdout = self.stdout_override if self.stdout_override is not None else f'ran: {command}'
        return CommandResult(
            exit_code=0,
            status='succeeded',
            stdout=stdout,
            stderr='',
            execution_id='exec-1',
        )

    async def read_file(self, path: SandboxPath) -> bytes:
        if self.read_error is not None:
            raise self.read_error
        return self.files[str(path)]

    async def write_file(self, path: SandboxPath, content: bytes) -> None:
        self.files[str(path)] = content

    async def create_snapshot(self, *, name: str | None = None) -> SnapshotResult:
        return SnapshotResult(snapshot_id='snap-001', name=name, status='creating')

    async def delete(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.delete_calls += 1
        if self.fail_delete:
            raise RuntimeError('delete failed')
        self.deleted = True

    async def aclose(self) -> None:
        await anyio.lowlevel.checkpoint()
        self.closed = True


def _dummy_run_context() -> RunContext[None]:
    return RunContext(deps=None, model=TestModel(), usage=RunUsage())


def test_missing_agentbox_sdk_raises_actionable_import_error(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setitem(sys.modules, 'sandbox_sdk', None)
    with pytest.raises(
        ImportError,
        match=r'pip install "pydantic-ai-gmicloud\[agentbox\] @ git\+https://github\.com/Ashish-Soni08/pydantic-ai-gmicloud\.git"',
    ):
        AgentBoxToolset.from_template('tpl-python', api_key=TEST_API_KEY)


@pytest.mark.parametrize(
    'bad_key',
    [
        'sbx-SECRET-trailing ',
        ' sbx-SECRET-leading',
        'sbx-SECRET-nonascii-\u00e9',
    ],
)
def test_agentbox_rejects_malformed_api_key_without_leaking_secret(bad_key: str) -> None:
    pytest.importorskip('sandbox_sdk')
    with pytest.raises(UserError) as exc_info:
        AgentBoxToolset.from_template('tpl-python', api_key=bad_key)
    exc = exc_info.value
    assert exc.__cause__ is None
    secret_core = bad_key.strip()
    assert secret_core not in str(exc)
    assert secret_core not in repr(exc)
    assert secret_core not in ''.join(traceback.format_exception(exc))


def test_source_models_reject_invalid_ids_and_timeouts_and_copy_env_vars() -> None:
    with pytest.raises(ValidationError):
        TemplateSource(template_id='   ')
    with pytest.raises(ValidationError):
        TemplateSource(template_id='tpl-1', timeout=0)
    with pytest.raises(ValidationError):
        TemplateSource(template_id='tpl-1', timeout=90_000)
    with pytest.raises(ValidationError):
        SnapshotSource(snapshot_id='')
    with pytest.raises(ValidationError):
        ExistingSandboxSource(sandbox_id='  ')
    with pytest.raises(ValidationError):
        EgressPolicy(allowed_hostnames=('   ',))

    caller_env = {'MODE': 'test'}
    src = TemplateSource(template_id='tpl-1', env_vars=caller_env)
    caller_env['MODE'] = 'mutated'
    assert src.env_vars == {'MODE': 'test'}

    blocked_all = EgressPolicy()
    assert blocked_all.allowed_hostnames == ()
    assert blocked_all.allowed_cidrs == ()


@pytest.mark.parametrize(
    'bad_base_url',
    [
        'ftp://sandbox.gmicloud.ai',
        'https://user:pass@sandbox.gmicloud.ai',
        'https://sandbox.gmicloud.ai?foo=1',
        ' https://sandbox.gmicloud.ai ',
    ],
)
def test_agentbox_toolset_validates_base_url(bad_base_url: str) -> None:
    async def factory(_src: SandboxSource) -> FakeSandboxSession:
        return FakeSandboxSession()

    with pytest.raises(UserError, match='base_url'):
        AgentBoxToolset(
            TemplateSource(template_id='tpl-1'),
            base_url=bad_base_url,
            _session_factory=factory,
        )


def test_public_factory_classmethods_configure_sources_and_defaults() -> None:
    pytest.importorskip('sandbox_sdk')
    t1 = AgentBoxToolset.from_template('tpl-1', api_key=TEST_API_KEY, timeout=120, egress=EgressPolicy())
    assert isinstance(t1._source, TemplateSource)  # pyright: ignore[reportPrivateUsage]
    assert t1._source.template_id == 'tpl-1'  # pyright: ignore[reportPrivateUsage]
    assert t1._auto_delete is True  # pyright: ignore[reportPrivateUsage]

    t2 = AgentBoxToolset.from_snapshot('snap-1', api_key=TEST_API_KEY, auto_delete=False)
    assert isinstance(t2._source, SnapshotSource)  # pyright: ignore[reportPrivateUsage]
    assert t2._source.snapshot_id == 'snap-1'  # pyright: ignore[reportPrivateUsage]
    assert t2._auto_delete is False  # pyright: ignore[reportPrivateUsage]

    t3 = AgentBoxToolset.from_existing('sbx-1', api_key=TEST_API_KEY)
    assert isinstance(t3._source, ExistingSandboxSource)  # pyright: ignore[reportPrivateUsage]
    assert t3._auto_delete is False  # pyright: ignore[reportPrivateUsage]


@pytest.mark.parametrize(
    'bad_path',
    [
        '',
        'foo.txt',
        './foo.txt',
        '/workspace/../etc/passwd',
        '/workspace/%2e%2e/etc/passwd',
        '/workspace/%2E%2E/secret',
        '/workspace/%252e%252e/etc/passwd',
        '/workspace/%2525252525252e%2525252525252e/etc/passwd',
        '/workspace/%5c..%5cetc/passwd',
        '/workspace/foo%00.txt',
        '/workspace/foo%0abar',
        '/workspace/./file.py',
        '/workspace\\file.py',
        '/workspace/bad\x00name',
    ],
)
def test_validate_sandbox_path_rejects_relative_and_traversal_paths(bad_path: str) -> None:
    with pytest.raises(ValueError):
        validate_sandbox_path(bad_path)


def test_validate_sandbox_path_accepts_clean_absolute_paths() -> None:
    assert validate_sandbox_path('/workspace/hello.py') == SandboxPath('/workspace/hello.py')
    assert validate_sandbox_path('/workspace/hello%20world.py') == SandboxPath('/workspace/hello%20world.py')


def test_truncate_text_is_deterministic() -> None:
    short, was_trunc = truncate_text('hello', 10)
    assert short == 'hello'
    assert was_trunc is False

    long_out, was_trunc = truncate_text('a' * 100, 30)
    assert was_trunc is True
    assert len(long_out) == 30
    assert long_out.endswith('...[truncated]')


@pytest.mark.asyncio
async def test_args_validator_returns_dict_and_supports_approval_required_composition() -> None:
    session = FakeSandboxSession(sandbox_id='sbx-approval')

    async def factory(_src: SandboxSource) -> FakeSandboxSession:
        return session

    toolset = AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=factory)
    ctx = _dummy_run_context()
    tools = await toolset.get_tools(ctx)

    validated = tools['sandbox_run_command'].args_validator.validate_json('{"command": "rm -rf /tmp/x"}')
    assert isinstance(validated, dict)
    validated_map = cast(dict[str, Any], validated)
    assert validated_map.get('command') == 'rm -rf /tmp/x'

    approval_checked: list[str] = []

    def needs_approval(_ctx: RunContext[None], _td: Any, args: dict[str, Any]) -> bool:
        cmd = str(args.get('command', ''))
        approval_checked.append(cmd)
        return 'rm ' in cmd

    guarded_toolset = toolset.approval_required(needs_approval)

    def handler(_request: httpx2.Request) -> httpx2.Response:
        return json_response(
            {
                'id': 'chatcmpl-approve-1',
                'object': 'chat.completion',
                'created': 1,
                'model': 'deepseek-ai/DeepSeek-V3.2',
                'choices': [
                    {
                        'index': 0,
                        'message': {
                            'role': 'assistant',
                            'content': None,
                            'tool_calls': [
                                {
                                    'id': 'tc_rm',
                                    'type': 'function',
                                    'function': {
                                        'name': 'sandbox_run_command',
                                        'arguments': '{"command": "rm -f /workspace/tmp.txt"}',
                                    },
                                }
                            ],
                        },
                        'finish_reason': 'tool_calls',
                    }
                ],
            }
        )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        agent = Agent(
            GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider),
            toolsets=[guarded_toolset],
            output_type=[str, DeferredToolRequests],
        )
        async with agent:
            result = await agent.run('Remove /workspace/tmp.txt')

    assert isinstance(result.output, DeferredToolRequests)
    assert len(result.output.approvals) == 1
    assert result.output.approvals[0].tool_name == 'sandbox_run_command'
    assert approval_checked == ['rm -f /workspace/tmp.txt']
    assert session.commands_run == []


@pytest.mark.asyncio
async def test_tool_operations_truncation_path_guards_and_snapshot_toggle() -> None:
    session = FakeSandboxSession(stdout_override='X' * 500)

    async def factory(_src: SandboxSource) -> FakeSandboxSession:
        return session

    toolset_no_snap = AgentBoxToolset(
        TemplateSource(template_id='tpl-py'),
        max_output_chars=50,
        allow_snapshots=False,
        _session_factory=factory,
    )
    ctx = _dummy_run_context()
    tools = await toolset_no_snap.get_tools(ctx)
    assert set(tools.keys()) == {'sandbox_run_command', 'sandbox_read_file', 'sandbox_write_file'}

    # Calling before __aenter__ fails cleanly.
    with pytest.raises(UserError, match='async with'):
        await toolset_no_snap.call_tool(
            'sandbox_run_command', {'command': 'echo hi'}, ctx, tools['sandbox_run_command']
        )

    async with toolset_no_snap:
        assert toolset_no_snap.state == 'connected'
        assert toolset_no_snap.sandbox_id == 'sbx-fake-1'

        cmd_res = await toolset_no_snap.call_tool(
            'sandbox_run_command',
            {'command': 'echo big', 'cwd': '/workspace'},
            ctx,
            tools['sandbox_run_command'],
        )
        assert isinstance(cmd_res, CommandResult)
        assert cmd_res.stdout_truncated is True
        assert len(cmd_res.stdout) == 50

        # Traversal paths fail before hitting the sandbox.
        with pytest.raises(ModelRetry, match=r'traversal|absolute'):
            await toolset_no_snap.call_tool(
                'sandbox_read_file',
                {'path': '/workspace/%252e%252e/etc/passwd'},
                ctx,
                tools['sandbox_read_file'],
            )
        with pytest.raises(ModelRetry, match='absolute'):
            await toolset_no_snap.call_tool(
                'sandbox_write_file',
                {'path': 'relative.txt', 'content': 'nope'},
                ctx,
                tools['sandbox_write_file'],
            )
        assert session.files == {}

        write_res = await toolset_no_snap.call_tool(
            'sandbox_write_file',
            {'path': '/workspace/data.txt', 'content': 'Z' * 100},
            ctx,
            tools['sandbox_write_file'],
        )
        assert write_res == FileWriteResult(path='/workspace/data.txt', bytes_written=100)

        read_res = await toolset_no_snap.call_tool(
            'sandbox_read_file',
            {'path': '/workspace/data.txt'},
            ctx,
            tools['sandbox_read_file'],
        )
        assert isinstance(read_res, FileReadResult)
        assert read_res.truncated is True
        assert read_res.bytes_read == 100
        assert len(read_res.content) == 50

    assert toolset_no_snap.state == 'closed'
    assert session.deleted is True
    assert session.closed is True

    # Verify allow_snapshots=True registers and runs sandbox_create_snapshot.
    snap_session = FakeSandboxSession(sandbox_id='sbx-snap')

    async def snap_factory(_src: SandboxSource) -> FakeSandboxSession:
        return snap_session

    toolset_with_snap = AgentBoxToolset(
        TemplateSource(template_id='tpl-py'),
        allow_snapshots=True,
        _session_factory=snap_factory,
    )
    snap_tools = await toolset_with_snap.get_tools(ctx)
    assert 'sandbox_create_snapshot' in snap_tools
    async with toolset_with_snap:
        snap_res = await toolset_with_snap.call_tool(
            'sandbox_create_snapshot',
            {'name': 'checkpoint-1'},
            ctx,
            snap_tools['sandbox_create_snapshot'],
        )
        assert snap_res == SnapshotResult(snapshot_id='snap-001', name='checkpoint-1', status='creating')


@pytest.mark.asyncio
async def test_teardown_runs_on_exception_cancellation_and_concurrent_aexit() -> None:
    # 1. Unhandled exception inside block preserves primary exception and still deletes/closes.
    err_session = FakeSandboxSession(sandbox_id='sbx-err', fail_delete=True)

    async def err_factory(_src: SandboxSource) -> FakeSandboxSession:
        return err_session

    with pytest.raises(ValueError, match='agent boom'):
        async with AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=err_factory):
            raise ValueError('agent boom')
    assert err_session.closed is True

    # 2. Task cancellation still completes async delete() inside shielded CancelScope.
    cancel_session = FakeSandboxSession(sandbox_id='sbx-cancel')

    async def cancel_factory(_src: SandboxSource) -> FakeSandboxSession:
        return cancel_session

    entered = anyio.Event()

    async def worker() -> None:
        async with AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=cancel_factory):
            entered.set()
            await anyio.sleep(60)

    async with anyio.create_task_group() as tg:
        tg.start_soon(worker)
        await entered.wait()
        tg.cancel_scope.cancel()

    assert cancel_session.deleted is True
    assert cancel_session.closed is True

    # 3. Concurrent __aexit__ when _entered_count == 1 never underflows or double-deletes.
    race_session = FakeSandboxSession(sandbox_id='sbx-race')

    async def race_factory(_src: SandboxSource) -> FakeSandboxSession:
        return race_session

    race_toolset = AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=race_factory)
    await race_toolset.__aenter__()
    async with anyio.create_task_group() as tg:
        tg.start_soon(race_toolset.__aexit__, None, None, None)
        tg.start_soon(race_toolset.__aexit__, None, None, None)

    assert race_toolset._entered_count == 0  # pyright: ignore[reportPrivateUsage]
    assert race_session.delete_calls == 1
    assert race_session.closed is True


@pytest.mark.asyncio
async def test_existing_sandbox_does_not_delete_unless_auto_delete_true() -> None:
    existing_session = FakeSandboxSession(sandbox_id='sbx-existing')

    async def existing_factory(_src: SandboxSource) -> FakeSandboxSession:
        return existing_session

    async with AgentBoxToolset(ExistingSandboxSource(sandbox_id='sbx-existing'), _session_factory=existing_factory):
        pass
    assert existing_session.deleted is False
    assert existing_session.closed is True

    existing_delete_session = FakeSandboxSession(sandbox_id='sbx-existing-del')

    async def existing_del_factory(_src: SandboxSource) -> FakeSandboxSession:
        return existing_delete_session

    async with AgentBoxToolset(
        ExistingSandboxSource(sandbox_id='sbx-existing-del'),
        auto_delete=True,
        _session_factory=existing_del_factory,
    ):
        pass
    assert existing_delete_session.deleted is True
    assert existing_delete_session.closed is True


@pytest.mark.asyncio
async def test_recoverable_sdk_errors_translated_to_model_retry() -> None:
    sandbox_sdk: Any = pytest.importorskip('sandbox_sdk')
    missing_err = sandbox_sdk.NotFoundError(404, 'File not found')
    session = FakeSandboxSession(sandbox_id='sbx-retry', read_error=missing_err)

    async def factory(_src: SandboxSource) -> FakeSandboxSession:
        return session

    toolset = AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=factory)
    ctx = _dummy_run_context()
    tools = await toolset.get_tools(ctx)
    async with toolset:
        with pytest.raises(ModelRetry, match='File not found'):
            await toolset.call_tool(
                'sandbox_read_file',
                {'path': '/workspace/missing.txt'},
                ctx,
                tools['sandbox_read_file'],
            )

    # Non-recoverable auth errors must still propagate instead of becoming ModelRetry.
    auth_err = sandbox_sdk.AuthenticationError(401, 'Invalid token')
    auth_session = FakeSandboxSession(sandbox_id='sbx-auth', read_error=auth_err)

    async def auth_factory(_src: SandboxSource) -> FakeSandboxSession:
        return auth_session

    auth_toolset = AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=auth_factory)
    async with auth_toolset:
        with pytest.raises(sandbox_sdk.AuthenticationError):
            await auth_toolset.call_tool(
                'sandbox_read_file',
                {'path': '/workspace/missing.txt'},
                ctx,
                tools['sandbox_read_file'],
            )


@pytest.mark.asyncio
async def test_sdk_session_adapter_and_open_sdk_session_offline(monkeypatch: pytest.MonkeyPatch) -> None:
    sandbox_sdk: Any = pytest.importorskip('sandbox_sdk')
    raw_response_cls: Any = sandbox_sdk._transport.RawResponse
    requests_seen: list[tuple[str, str, dict[str, Any] | None]] = []

    async def fake_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> Any:
        del headers, timeout_s
        parsed_body: dict[str, Any] | None = None
        if body and body.startswith(b'{'):
            parsed_body = json.loads(body.decode('utf-8'))
        requests_seen.append((method, url, parsed_body))

        if method == 'POST' and url.endswith('/sandboxes'):
            return raw_response_cls(
                status_code=200,
                headers={'content-type': 'application/json'},
                body=json.dumps({'id': 'sbx-sdk-1', 'state': 'running'}).encode('utf-8'),
            )
        if method == 'POST' and '/connect' in url:
            return raw_response_cls(
                status_code=200,
                headers={'content-type': 'application/json'},
                body=json.dumps(
                    {
                        'id': 'sbx-sdk-1',
                        'state': 'running',
                        'domain': 'sandbox.local',
                        'sandbox_key': 'dp1',
                        'sandbox_access_token': 'dp-token-1',
                    }
                ).encode('utf-8'),
            )
        if method == 'POST' and '/executions' in url:
            # Terminal 'error' status must NOT trigger extra polling requests.
            return raw_response_cls(
                status_code=200,
                headers={'content-type': 'application/json'},
                body=json.dumps(
                    {
                        'execution_id': 'exec-err-1',
                        'status': 'error',
                        'exit_code': 1,
                        'stdout': '',
                        'stderr': 'command errored',
                    }
                ).encode('utf-8'),
            )
        if method == 'GET' and '/files' in url:
            return raw_response_cls(status_code=200, headers={}, body=b'hello-bytes')
        if method == 'POST' and '/files' in url:
            return raw_response_cls(status_code=200, headers={'content-type': 'application/json'}, body=b'{}')
        if method == 'POST' and '/snapshots' in url:
            return raw_response_cls(
                status_code=200,
                headers={'content-type': 'application/json'},
                body=json.dumps({'status': 'creating'}).encode('utf-8'),
            )
        if method == 'DELETE' and '/sandboxes/sbx-sdk-1' in url:
            return raw_response_cls(status_code=404, headers={'content-type': 'application/json'}, body=b'{}')
        raise AssertionError(f'Unexpected SDK request: {method} {url}')

    real_client_cls = sandbox_sdk.AsyncSandboxClient

    def _make_client(**kwargs: Any) -> Any:
        return real_client_cls(transport=fake_transport, **kwargs)

    monkeypatch.setattr(sandbox_sdk, 'AsyncSandboxClient', _make_client)

    session = await _open_sdk_session(
        TemplateSource(
            template_id='tpl-sdk',
            egress=EgressPolicy(allowed_hostnames=('pypi.org',)),
        ),
        api_key=TEST_API_KEY,
        base_url='https://sandbox.local',
    )
    assert isinstance(session, _GMISandboxSession)
    assert session.sandbox_id == 'sbx-sdk-1'

    # Verify egress_control was sent on create.
    create_reqs = [req for req in requests_seen if req[0] == 'POST' and req[1].endswith('/sandboxes')]
    assert len(create_reqs) == 1
    assert create_reqs[0][2] is not None
    assert create_reqs[0][2]['egress_control'] is True

    # Run command returning terminal 'error' -> zero extra GET /executions polls.
    cmd_res = await session.run_command('false', timeout_seconds=10)
    assert cmd_res.status == 'error'
    assert cmd_res.exit_code == 1
    assert cmd_res.stderr == 'command errored'
    assert not any(m == 'GET' and '/executions' in u for m, u, _ in requests_seen)

    await session.write_file(SandboxPath('/workspace/a.txt'), b'hi')
    assert await session.read_file(SandboxPath('/workspace/a.txt')) == b'hello-bytes'

    # Snapshot missing snapshot_id raises RuntimeError instead of returning empty ID.
    with pytest.raises(RuntimeError, match='snapshot_id'):
        await session.create_snapshot(name='bad-snap')

    # Delete ignores 404 NotFoundError cleanly.
    await session.delete()
    await session.aclose()

    # Verify _open_sdk_session cleans up newly created sandbox if connect() fails.
    cleanup_requests: list[tuple[str, str]] = []

    async def failing_connect_transport(
        method: str,
        url: str,
        headers: Mapping[str, str],
        body: bytes | None,
        timeout_s: float,
    ) -> Any:
        del headers, body, timeout_s
        cleanup_requests.append((method, url))
        if method == 'POST' and url.endswith('/sandboxes'):
            return raw_response_cls(
                status_code=200,
                headers={'content-type': 'application/json'},
                body=json.dumps({'id': 'sbx-cleanup-1', 'state': 'running'}).encode('utf-8'),
            )
        if method == 'POST' and '/connect' in url:
            return raw_response_cls(
                status_code=500,
                headers={'content-type': 'application/json'},
                body=json.dumps({'message': 'connect boom'}).encode('utf-8'),
            )
        if method == 'DELETE' and '/sandboxes/sbx-cleanup-1' in url:
            return raw_response_cls(status_code=200, headers={'content-type': 'application/json'}, body=b'{}')
        raise AssertionError(f'Unexpected request: {method} {url}')

    def _make_failing_client(**kwargs: Any) -> Any:
        return real_client_cls(transport=failing_connect_transport, **kwargs)

    monkeypatch.setattr(sandbox_sdk, 'AsyncSandboxClient', _make_failing_client)
    with pytest.raises(sandbox_sdk.ServerError):
        await _open_sdk_session(
            SnapshotSource(snapshot_id='snap-fail-1'),
            api_key=TEST_API_KEY,
            base_url='https://sandbox.local',
        )
    assert any(m == 'DELETE' and '/sandboxes/sbx-cleanup-1' in u for m, u in cleanup_requests)


@pytest.mark.asyncio
async def test_agent_runs_sandbox_tools_end_to_end() -> None:
    session = FakeSandboxSession(sandbox_id='sbx-e2e')

    async def factory(_src: SandboxSource) -> FakeSandboxSession:
        return session

    turn = 0

    def handler(request: httpx2.Request) -> httpx2.Response:
        nonlocal turn
        turn += 1
        body = json.loads(request.content.decode('utf-8'))
        if turn == 1:
            tool_names = {t['function']['name'] for t in body['tools']}
            assert 'sandbox_write_file' in tool_names
            assert 'sandbox_run_command' in tool_names
            return json_response(
                {
                    'id': 'chatcmpl-sbx-1',
                    'object': 'chat.completion',
                    'created': 1,
                    'model': 'deepseek-ai/DeepSeek-V3.2',
                    'choices': [
                        {
                            'index': 0,
                            'message': {
                                'role': 'assistant',
                                'content': None,
                                'tool_calls': [
                                    {
                                        'id': 'tc_1',
                                        'type': 'function',
                                        'function': {
                                            'name': 'sandbox_write_file',
                                            'arguments': '{"path": "/workspace/hello.py", "content": "print(42)"}',
                                        },
                                    }
                                ],
                            },
                            'finish_reason': 'tool_calls',
                        }
                    ],
                }
            )
        return json_response(
            {
                'id': 'chatcmpl-sbx-2',
                'object': 'chat.completion',
                'created': 2,
                'model': 'deepseek-ai/DeepSeek-V3.2',
                'choices': [
                    {
                        'index': 0,
                        'message': {'role': 'assistant', 'content': 'Wrote /workspace/hello.py.'},
                        'finish_reason': 'stop',
                    }
                ],
            }
        )

    async with make_mock_client(handler) as http_client:
        provider = GMICloudProvider(api_key=TEST_API_KEY, http_client=http_client)
        toolset = AgentBoxToolset(TemplateSource(template_id='tpl-py'), _session_factory=factory)
        agent = Agent(GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider), toolsets=[toolset])
        async with agent:
            result = await agent.run('Create /workspace/hello.py')

    assert result.output == 'Wrote /workspace/hello.py.'
    assert session.files == {'/workspace/hello.py': b'print(42)'}
    assert session.deleted is True
    assert session.closed is True
