"""Behavioral offline tests for optional ``AgentBoxToolset``."""

from __future__ import annotations

import json
import sys

import anyio
import anyio.lowlevel
import httpx2
import pytest
from pydantic import ValidationError
from pydantic_ai import Agent
from pydantic_ai._run_context import RunContext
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
    ) -> None:
        self._sandbox_id = sandbox_id
        self.stdout_override = stdout_override
        self.fail_delete = fail_delete
        self.files: dict[str, bytes] = {}
        self.commands_run: list[tuple[str, str | None, int]] = []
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
        return self.files[str(path)]

    async def write_file(self, path: SandboxPath, content: bytes) -> None:
        self.files[str(path)] = content

    async def create_snapshot(self, *, name: str | None = None) -> SnapshotResult:
        return SnapshotResult(snapshot_id='snap-001', name=name, status='creating')

    async def delete(self) -> None:
        await anyio.lowlevel.checkpoint()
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
    with pytest.raises(ImportError, match=r'pip install "pydantic-ai-gmicloud\[agentbox\]"'):
        AgentBoxToolset.from_template('tpl-python', api_key=TEST_API_KEY)


def test_source_models_reject_invalid_ids_and_timeouts() -> None:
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

    blocked_all = EgressPolicy()
    assert blocked_all.allowed_hostnames == ()
    assert blocked_all.allowed_cidrs == ()


@pytest.mark.parametrize(
    'bad_path',
    [
        '',
        'foo.txt',
        './foo.txt',
        '/workspace/../etc/passwd',
        '/workspace/%2e%2e/etc/passwd',
        '/workspace/%2E%2E/secret',
        '/workspace/./file.py',
        '/workspace\\file.py',
        '/workspace/bad\x00name',
    ],
)
def test_validate_sandbox_path_rejects_relative_and_traversal_paths(bad_path: str) -> None:
    with pytest.raises(ValueError):
        validate_sandbox_path(bad_path)


def test_truncate_text_is_deterministic() -> None:
    short, was_trunc = truncate_text('hello', 10)
    assert short == 'hello'
    assert was_trunc is False

    long_out, was_trunc = truncate_text('a' * 100, 30)
    assert was_trunc is True
    assert len(long_out) == 30
    assert long_out.endswith('...[truncated]')


@pytest.mark.asyncio
async def test_tool_operations_truncation_path_guards_and_snapshot_toggle() -> None:
    session = FakeSandboxSession(stdout_override='X' * 500)

    async def factory(_src: SandboxSource) -> FakeSandboxSession:
        return session

    toolset_no_snap = AgentBoxToolset.from_template(
        'tpl-py',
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
                {'path': '/workspace/%2e%2e/etc/passwd'},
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

    toolset_with_snap = AgentBoxToolset.from_template(
        'tpl-py',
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
async def test_teardown_runs_on_exception_and_cancellation() -> None:
    # 1. Unhandled exception inside block preserves primary exception and still deletes/closes.
    err_session = FakeSandboxSession(sandbox_id='sbx-err', fail_delete=True)

    async def err_factory(_src: SandboxSource) -> FakeSandboxSession:
        return err_session

    with pytest.raises(ValueError, match='agent boom'):
        async with AgentBoxToolset.from_template('tpl-py', _session_factory=err_factory):
            raise ValueError('agent boom')
    assert err_session.closed is True

    # 2. Task cancellation still completes async delete() inside shielded CancelScope.
    cancel_session = FakeSandboxSession(sandbox_id='sbx-cancel')

    async def cancel_factory(_src: SandboxSource) -> FakeSandboxSession:
        return cancel_session

    entered = anyio.Event()

    async def worker() -> None:
        async with AgentBoxToolset.from_template('tpl-py', _session_factory=cancel_factory):
            entered.set()
            await anyio.sleep(60)

    async with anyio.create_task_group() as tg:
        tg.start_soon(worker)
        await entered.wait()
        tg.cancel_scope.cancel()

    assert cancel_session.deleted is True
    assert cancel_session.closed is True


@pytest.mark.asyncio
async def test_existing_sandbox_does_not_delete_unless_auto_delete_true() -> None:
    existing_session = FakeSandboxSession(sandbox_id='sbx-existing')

    async def existing_factory(_src: SandboxSource) -> FakeSandboxSession:
        return existing_session

    async with AgentBoxToolset.from_existing('sbx-existing', _session_factory=existing_factory):
        pass
    assert existing_session.deleted is False
    assert existing_session.closed is True

    existing_delete_session = FakeSandboxSession(sandbox_id='sbx-existing-del')

    async def existing_del_factory(_src: SandboxSource) -> FakeSandboxSession:
        return existing_delete_session

    async with AgentBoxToolset.from_existing(
        'sbx-existing-del',
        auto_delete=True,
        _session_factory=existing_del_factory,
    ):
        pass
    assert existing_delete_session.deleted is True
    assert existing_delete_session.closed is True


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
        toolset = AgentBoxToolset.from_template('tpl-py', _session_factory=factory)
        agent = Agent(GMICloudModel('deepseek-ai/DeepSeek-V3.2', provider=provider), toolsets=[toolset])
        async with agent:
            result = await agent.run('Create /workspace/hello.py')

    assert result.output == 'Wrote /workspace/hello.py.'
    assert session.files == {'/workspace/hello.py': b'print(42)'}
    assert session.deleted is True
    assert session.closed is True
