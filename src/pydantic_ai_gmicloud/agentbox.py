"""Optional PydanticAI ``AbstractToolset`` backed by GMI Sandbox SDK (AgentBox)."""

from __future__ import annotations

import contextlib
import functools
import importlib
from collections.abc import Awaitable, Callable
from typing import Annotated, Any, Literal, NewType, Protocol, Self, TypeAlias, cast
from urllib.parse import unquote

import anyio
from pydantic import BaseModel, ConfigDict, Field, SecretStr, TypeAdapter, field_validator
from pydantic_ai._run_context import RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets.abstract import AbstractToolset, SchemaValidatorProt, ToolsetTool

from ._config import resolve_secret, validate_header_value

SandboxPath = NewType('SandboxPath', str)
LifecycleState: TypeAlias = Literal['uninitialized', 'connected', 'closed']

_INSTALL_HINT = (
    'The optional `gmi-sandbox-sdk` package is required for `AgentBoxToolset`. '
    'Install it with: pip install "pydantic-ai-gmicloud[agentbox]"'
)
_SYNC_WAIT_CAP_SECONDS = 25


def require_agentbox_sdk() -> Any:
    """Import and return ``sandbox_sdk``, raising a helpful ``ImportError`` if missing."""
    try:
        return importlib.import_module('sandbox_sdk')
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def validate_sandbox_path(path: str) -> SandboxPath:
    """Validate that ``path`` is an absolute sandbox path free of traversal segments."""
    if not path or not path.strip():
        raise ValueError('Sandbox path must be a non-empty absolute path.')
    if any(ord(ch) < 32 or ord(ch) == 127 for ch in path):
        raise ValueError('Sandbox path must not contain control characters.')
    if '\\' in path:
        raise ValueError('Sandbox path must use forward slashes (`/`).')

    decoded = unquote(path)
    for candidate in (path, decoded):
        if not candidate.startswith('/'):
            raise ValueError(f'Sandbox path must be absolute (start with `/`): {path!r}')
        segments = candidate.split('/')
        if any(seg in ('.', '..') for seg in segments):
            raise ValueError(f'Sandbox path must not contain traversal segments (`.` or `..`): {path!r}')

    return SandboxPath(path)


def truncate_text(text: str, max_chars: int) -> tuple[str, bool]:
    """Deterministically truncate ``text`` to at most ``max_chars`` characters."""
    if len(text) <= max_chars:
        return text, False
    marker = '\n...[truncated]'
    if max_chars <= len(marker):
        return text[:max_chars], True
    return text[: max_chars - len(marker)] + marker, True


class EgressPolicy(BaseModel):
    """Outbound network allowlist for a GMI Cloud sandbox.

    Passing ``EgressPolicy()`` enables ``egress_control=True`` with empty allowlists,
    blocking all outbound internet access from the sandbox.
    """

    model_config = ConfigDict(frozen=True)

    allowed_hostnames: tuple[str, ...] = ()
    allowed_cidrs: tuple[str, ...] = ()

    @field_validator('allowed_hostnames', 'allowed_cidrs')
    @classmethod
    def _validate_entries(cls, values: tuple[str, ...]) -> tuple[str, ...]:
        cleaned: list[str] = []
        for entry in values:
            stripped = entry.strip()
            if not stripped:
                raise ValueError('Egress allowlist entries must be non-empty strings.')
            if any(ord(ch) < 32 or ord(ch) == 127 for ch in stripped):
                raise ValueError('Egress allowlist entries must not contain control characters.')
            cleaned.append(stripped)
        return tuple(cleaned)


class TemplateSource(BaseModel):
    """Create a fresh sandbox from a GMI Cloud template."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['template'] = 'template'
    template_id: str = Field(min_length=1)
    idc_name: str | None = None
    timeout: int = Field(default=300, ge=1, le=86400)
    env_vars: dict[str, str] | None = None
    egress: EgressPolicy | None = None

    @field_validator('template_id')
    @classmethod
    def _validate_template_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError('`template_id` must be a non-empty string.')
        return stripped


class SnapshotSource(BaseModel):
    """Create a fresh sandbox from a GMI Cloud snapshot."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['snapshot'] = 'snapshot'
    snapshot_id: str = Field(min_length=1)
    idc_name: str | None = None
    timeout: int = Field(default=300, ge=1, le=86400)
    env_vars: dict[str, str] | None = None
    egress: EgressPolicy | None = None

    @field_validator('snapshot_id')
    @classmethod
    def _validate_snapshot_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError('`snapshot_id` must be a non-empty string.')
        return stripped


class ExistingSandboxSource(BaseModel):
    """Attach to an already-running GMI Cloud sandbox by ID."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['existing'] = 'existing'
    sandbox_id: str = Field(min_length=1)

    @field_validator('sandbox_id')
    @classmethod
    def _validate_sandbox_id(cls, value: str) -> str:
        stripped = value.strip()
        if not stripped:
            raise ValueError('`sandbox_id` must be a non-empty string.')
        return stripped


SandboxSource: TypeAlias = Annotated[
    TemplateSource | SnapshotSource | ExistingSandboxSource,
    Field(discriminator='kind'),
]


class CommandResult(BaseModel):
    """Structured result from running a command inside the sandbox."""

    model_config = ConfigDict(frozen=True)

    exit_code: int | None
    status: str | None = None
    stdout: str = ''
    stderr: str = ''
    stdout_truncated: bool = False
    stderr_truncated: bool = False
    execution_id: str | None = None


class FileReadResult(BaseModel):
    """Structured result from reading a file inside the sandbox."""

    model_config = ConfigDict(frozen=True)

    path: str
    content: str
    truncated: bool = False
    bytes_read: int


class FileWriteResult(BaseModel):
    """Structured result from writing a file inside the sandbox."""

    model_config = ConfigDict(frozen=True)

    path: str
    bytes_written: int


class SnapshotResult(BaseModel):
    """Structured result from creating a sandbox snapshot."""

    model_config = ConfigDict(frozen=True)

    snapshot_id: str
    name: str | None = None
    status: str | None = None


class SandboxSessionProtocol(Protocol):
    """Internal protocol isolating ``AgentBoxToolset`` from ``gmi-sandbox-sdk`` transport."""

    @property
    def sandbox_id(self) -> str: ...

    async def run_command(
        self,
        command: str,
        *,
        cwd: SandboxPath | None = None,
        timeout_seconds: int = 25,
    ) -> CommandResult: ...

    async def read_file(self, path: SandboxPath) -> bytes: ...

    async def write_file(self, path: SandboxPath, content: bytes) -> None: ...

    async def create_snapshot(self, *, name: str | None = None) -> SnapshotResult: ...

    async def delete(self) -> None: ...

    async def aclose(self) -> None: ...


SessionFactory: TypeAlias = Callable[[SandboxSource], Awaitable[SandboxSessionProtocol]]


class _RunCommandArgs(BaseModel):
    command: str = Field(min_length=1, description='Shell command to execute inside the sandbox.')
    cwd: str | None = Field(default=None, description='Optional absolute working directory inside the sandbox.')
    timeout_seconds: int = Field(
        default=25,
        ge=1,
        le=3600,
        description='Maximum command execution time in seconds.',
    )


class _ReadFileArgs(BaseModel):
    path: str = Field(min_length=1, description='Absolute path inside the sandbox to read.')


class _WriteFileArgs(BaseModel):
    path: str = Field(min_length=1, description='Absolute path inside the sandbox to write.')
    content: str = Field(description='UTF-8 text content to write to the file.')


class _CreateSnapshotArgs(BaseModel):
    name: str | None = Field(default=None, description='Optional human-readable snapshot name.')


_RUN_COMMAND_ADAPTER: TypeAdapter[_RunCommandArgs] = TypeAdapter(_RunCommandArgs)
_READ_FILE_ADAPTER: TypeAdapter[_ReadFileArgs] = TypeAdapter(_ReadFileArgs)
_WRITE_FILE_ADAPTER: TypeAdapter[_WriteFileArgs] = TypeAdapter(_WriteFileArgs)
_CREATE_SNAPSHOT_ADAPTER: TypeAdapter[_CreateSnapshotArgs] = TypeAdapter(_CreateSnapshotArgs)


class _GMISandboxSession:
    """Concrete :class:`SandboxSessionProtocol` wrapping ``sandbox_sdk.AsyncSandboxClient``."""

    def __init__(self, *, client: Any, sandbox: Any, not_found_error_cls: type[BaseException]) -> None:
        self._client = client
        self._sandbox = sandbox
        self._not_found_error_cls = not_found_error_cls

    @property
    def sandbox_id(self) -> str:
        return str(self._sandbox.sandbox_id)

    async def run_command(
        self,
        command: str,
        *,
        cwd: SandboxPath | None = None,
        timeout_seconds: int = 25,
    ) -> CommandResult:
        if timeout_seconds <= _SYNC_WAIT_CAP_SECONDS:
            execution = await self._sandbox.commands.run(
                command,
                cwd=str(cwd) if cwd is not None else None,
                wait=True,
                wait_timeout_seconds=timeout_seconds,
                execution_timeout_seconds=timeout_seconds,
            )
            status_val = _status_to_str(execution.status)
            if status_val not in ('succeeded', 'failed', 'timed_out', 'canceled', 'cancelled', 'completed'):
                await execution.wait(timeout=float(timeout_seconds))
        else:
            execution = await self._sandbox.commands.run(
                command,
                cwd=str(cwd) if cwd is not None else None,
                wait=False,
                execution_timeout_seconds=timeout_seconds,
            )
            await execution.wait(timeout=float(timeout_seconds))

        return CommandResult(
            exit_code=execution.exit_code,
            status=_status_to_str(execution.status),
            stdout=execution.stdout or '',
            stderr=execution.stderr or '',
            stdout_truncated=bool(execution.stdout_truncated),
            stderr_truncated=bool(execution.stderr_truncated),
            execution_id=str(execution.execution_id) if execution.execution_id is not None else None,
        )

    async def read_file(self, path: SandboxPath) -> bytes:
        data: bytes = await self._sandbox.files.read(str(path))
        return data

    async def write_file(self, path: SandboxPath, content: bytes) -> None:
        await self._sandbox.files.write(str(path), content)

    async def create_snapshot(self, *, name: str | None = None) -> SnapshotResult:
        snapshot = await self._sandbox.create_snapshot(name=name)
        snap_id = getattr(snapshot, 'snapshot_id', None) or getattr(snapshot, 'id', None) or ''
        snap_name = getattr(snapshot, 'name', None) or name
        snap_status = _status_to_str(getattr(snapshot, 'status', None))
        return SnapshotResult(
            snapshot_id=str(snap_id),
            name=str(snap_name) if snap_name is not None else None,
            status=snap_status,
        )

    async def delete(self) -> None:
        try:
            await self._sandbox.delete()
        except self._not_found_error_cls:
            return

    async def aclose(self) -> None:
        await self._client.aclose()


def _status_to_str(value: object) -> str | None:
    if value is None:
        return None
    enum_val = getattr(value, 'value', None)
    if isinstance(enum_val, str):
        return enum_val
    return str(value)


async def _open_sdk_session(
    source: SandboxSource,
    *,
    api_key: str,
    base_url: str | None,
) -> SandboxSessionProtocol:
    sdk = require_agentbox_sdk()
    client: Any = sdk.AsyncSandboxClient(api_key=api_key, base_url=base_url)
    sandbox: Any = None
    created_new = False

    try:
        match source:
            case TemplateSource():
                egress_kwargs: dict[str, Any] = {}
                if source.egress is not None:
                    egress_kwargs['egress_control'] = True
                    egress_kwargs['egress'] = {
                        'allowed_hostnames': list(source.egress.allowed_hostnames),
                        'allowed_cidrs': list(source.egress.allowed_cidrs),
                    }
                sandbox = await client.sandboxes.create(
                    template_id=source.template_id,
                    idc_name=source.idc_name,
                    timeout=source.timeout,
                    env_vars=source.env_vars,
                    **egress_kwargs,
                )
                created_new = True
                await sandbox.wait_until_running()
                await sandbox.connect()
            case SnapshotSource():
                egress_kwargs = {}
                if source.egress is not None:
                    egress_kwargs['egress_control'] = True
                    egress_kwargs['egress'] = {
                        'allowed_hostnames': list(source.egress.allowed_hostnames),
                        'allowed_cidrs': list(source.egress.allowed_cidrs),
                    }
                sandbox = await client.sandboxes.create(
                    snapshot_id=source.snapshot_id,
                    idc_name=source.idc_name,
                    timeout=source.timeout,
                    env_vars=source.env_vars,
                    **egress_kwargs,
                )
                created_new = True
                await sandbox.wait_until_running()
                await sandbox.connect()
            case ExistingSandboxSource():
                sandbox = await client.sandboxes.get(source.sandbox_id)
                await sandbox.connect()
    except BaseException:
        with anyio.CancelScope(shield=True):
            if created_new and sandbox is not None:
                with contextlib.suppress(BaseException):
                    await sandbox.delete()
            with contextlib.suppress(BaseException):
                await client.aclose()
        raise

    return _GMISandboxSession(
        client=client,
        sandbox=sandbox,
        not_found_error_cls=sdk.NotFoundError,
    )


class AgentBoxToolset(AbstractToolset[Any]):
    """Leak-proof PydanticAI ``AbstractToolset`` backed by GMI Cloud AgentBox / Sandbox SDK.

    Provisions or connects to an isolated cloud sandbox on ``__aenter__``, exposes bounded
    command execution and file I/O tools to PydanticAI agents, and guarantees shielded
    teardown on exit, exception, or task cancellation so sandboxes do not keep billing.
    """

    def __init__(
        self,
        source: SandboxSource,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        auto_delete: bool | None = None,
        max_output_chars: int = 16_000,
        max_command_timeout_seconds: int = 120,
        allow_snapshots: bool = False,
        tool_prefix: str = 'sandbox_',
        id: str = 'gmi-agentbox',
        _session_factory: SessionFactory | None = None,
    ) -> None:
        if max_output_chars < 1:
            raise UserError('`max_output_chars` must be at least 1.')
        if not (1 <= max_command_timeout_seconds <= 3600):
            raise UserError('`max_command_timeout_seconds` must be between 1 and 3600.')
        if not id or not id.strip():
            raise UserError('`id` must be a non-empty string.')

        self._source: SandboxSource = source
        self._owns_sandbox = not isinstance(source, ExistingSandboxSource)
        self._auto_delete = self._owns_sandbox if auto_delete is None else auto_delete
        self._max_output_chars = max_output_chars
        self._max_command_timeout_seconds = max_command_timeout_seconds
        self._allow_snapshots = allow_snapshots
        self._tool_prefix = tool_prefix
        self._id = id
        self._base_url = base_url

        if _session_factory is not None:
            self._session_factory: SessionFactory = _session_factory
        else:
            # Fail fast with an actionable install hint when [agentbox] extra is missing.
            require_agentbox_sdk()
            resolved_key = resolve_secret(api_key, env_var='GMI_SANDBOX_API_KEY')
            if resolved_key is None:
                raise UserError(
                    'Set the `GMI_SANDBOX_API_KEY` environment variable or pass `api_key` to `AgentBoxToolset(...)`.'
                )
            validated_key = validate_header_value(resolved_key, field_name='api_key')

            async def _factory(src: SandboxSource) -> SandboxSessionProtocol:
                return await _open_sdk_session(src, api_key=validated_key, base_url=self._base_url)

            self._session_factory = _factory

        self._state: LifecycleState = 'uninitialized'
        self._session: SandboxSessionProtocol | None = None
        self._entered_count = 0

    @classmethod
    def from_template(
        cls,
        template_id: str,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        idc_name: str | None = None,
        timeout: int = 300,
        env_vars: dict[str, str] | None = None,
        auto_delete: bool = True,
        egress: EgressPolicy | None = None,
        max_output_chars: int = 16_000,
        max_command_timeout_seconds: int = 120,
        allow_snapshots: bool = False,
        tool_prefix: str = 'sandbox_',
        id: str = 'gmi-agentbox',
        _session_factory: SessionFactory | None = None,
    ) -> AgentBoxToolset:
        """Create an :class:`AgentBoxToolset` that provisions a new sandbox from ``template_id``."""
        source = TemplateSource(
            template_id=template_id,
            idc_name=idc_name,
            timeout=timeout,
            env_vars=env_vars,
            egress=egress,
        )
        return cls(
            source,
            api_key=api_key,
            base_url=base_url,
            auto_delete=auto_delete,
            max_output_chars=max_output_chars,
            max_command_timeout_seconds=max_command_timeout_seconds,
            allow_snapshots=allow_snapshots,
            tool_prefix=tool_prefix,
            id=id,
            _session_factory=_session_factory,
        )

    @classmethod
    def from_snapshot(
        cls,
        snapshot_id: str,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        idc_name: str | None = None,
        timeout: int = 300,
        env_vars: dict[str, str] | None = None,
        auto_delete: bool = True,
        egress: EgressPolicy | None = None,
        max_output_chars: int = 16_000,
        max_command_timeout_seconds: int = 120,
        allow_snapshots: bool = False,
        tool_prefix: str = 'sandbox_',
        id: str = 'gmi-agentbox',
        _session_factory: SessionFactory | None = None,
    ) -> AgentBoxToolset:
        """Create an :class:`AgentBoxToolset` that provisions a new sandbox from ``snapshot_id``."""
        source = SnapshotSource(
            snapshot_id=snapshot_id,
            idc_name=idc_name,
            timeout=timeout,
            env_vars=env_vars,
            egress=egress,
        )
        return cls(
            source,
            api_key=api_key,
            base_url=base_url,
            auto_delete=auto_delete,
            max_output_chars=max_output_chars,
            max_command_timeout_seconds=max_command_timeout_seconds,
            allow_snapshots=allow_snapshots,
            tool_prefix=tool_prefix,
            id=id,
            _session_factory=_session_factory,
        )

    @classmethod
    def from_existing(
        cls,
        sandbox_id: str,
        *,
        api_key: str | SecretStr | None = None,
        base_url: str | None = None,
        auto_delete: bool = False,
        max_output_chars: int = 16_000,
        max_command_timeout_seconds: int = 120,
        allow_snapshots: bool = False,
        tool_prefix: str = 'sandbox_',
        id: str = 'gmi-agentbox',
        _session_factory: SessionFactory | None = None,
    ) -> AgentBoxToolset:
        """Create an :class:`AgentBoxToolset` attached to an existing sandbox."""
        source = ExistingSandboxSource(sandbox_id=sandbox_id)
        return cls(
            source,
            api_key=api_key,
            base_url=base_url,
            auto_delete=auto_delete,
            max_output_chars=max_output_chars,
            max_command_timeout_seconds=max_command_timeout_seconds,
            allow_snapshots=allow_snapshots,
            tool_prefix=tool_prefix,
            id=id,
            _session_factory=_session_factory,
        )

    @functools.cached_property
    def _enter_lock(self) -> anyio.Lock:
        return anyio.Lock()

    @property
    def id(self) -> str:
        return self._id

    @property
    def state(self) -> LifecycleState:
        return self._state

    @property
    def sandbox_id(self) -> str | None:
        return self._session.sandbox_id if self._session is not None else None

    async def __aenter__(self) -> Self:
        async with self._enter_lock:
            if self._entered_count == 0:
                self._session = await self._session_factory(self._source)
                self._state = 'connected'
            self._entered_count += 1
        return self

    async def __aexit__(self, *args: Any) -> bool | None:
        exc_val = args[1] if len(args) > 1 else None
        if self._entered_count == 0:
            return None

        cleanup_error: BaseException | None = None
        with anyio.CancelScope(shield=True):
            async with self._enter_lock:
                self._entered_count -= 1
                if self._entered_count == 0:
                    session = self._session
                    self._session = None
                    self._state = 'closed'
                    if session is not None:
                        if self._auto_delete:
                            try:
                                await session.delete()
                            except BaseException as err:
                                cleanup_error = err
                        try:
                            await session.aclose()
                        except BaseException as err:
                            if cleanup_error is None:
                                cleanup_error = err

        if cleanup_error is not None and exc_val is None:
            raise cleanup_error
        return None

    async def get_tools(self, ctx: RunContext[Any]) -> dict[str, ToolsetTool[Any]]:
        del ctx
        prefix = self._tool_prefix
        tools: dict[str, ToolsetTool[Any]] = {
            f'{prefix}run_command': ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=f'{prefix}run_command',
                    description=(
                        'Execute a shell command inside the isolated GMI Cloud sandbox and '
                        'return exit_code, stdout, stderr, and truncation flags.'
                    ),
                    parameters_json_schema=_RUN_COMMAND_ADAPTER.json_schema(),
                ),
                max_retries=2,
                args_validator=cast(SchemaValidatorProt, _RUN_COMMAND_ADAPTER.validator),
            ),
            f'{prefix}read_file': ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=f'{prefix}read_file',
                    description='Read a UTF-8 text file at an absolute path inside the GMI Cloud sandbox.',
                    parameters_json_schema=_READ_FILE_ADAPTER.json_schema(),
                ),
                max_retries=2,
                args_validator=cast(SchemaValidatorProt, _READ_FILE_ADAPTER.validator),
            ),
            f'{prefix}write_file': ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=f'{prefix}write_file',
                    description='Write UTF-8 text content to an absolute path inside the GMI Cloud sandbox.',
                    parameters_json_schema=_WRITE_FILE_ADAPTER.json_schema(),
                ),
                max_retries=2,
                args_validator=cast(SchemaValidatorProt, _WRITE_FILE_ADAPTER.validator),
            ),
        }

        if self._allow_snapshots:
            tools[f'{prefix}create_snapshot'] = ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=f'{prefix}create_snapshot',
                    description='Create a durable snapshot of the current GMI Cloud sandbox filesystem.',
                    parameters_json_schema=_CREATE_SNAPSHOT_ADAPTER.json_schema(),
                ),
                max_retries=1,
                args_validator=cast(SchemaValidatorProt, _CREATE_SNAPSHOT_ADAPTER.validator),
            )

        return tools

    async def call_tool(
        self,
        name: str,
        tool_args: dict[str, Any],
        ctx: RunContext[Any],
        tool: ToolsetTool[Any],
    ) -> Any:
        del ctx, tool
        if self._state != 'connected' or self._session is None:
            raise UserError('AgentBoxToolset must be entered with `async with` before calling tools.')

        prefix = self._tool_prefix
        session = self._session

        if name == f'{prefix}run_command':
            args = _RUN_COMMAND_ADAPTER.validate_python(tool_args)
            cwd_path: SandboxPath | None = None
            if args.cwd is not None:
                try:
                    cwd_path = validate_sandbox_path(args.cwd)
                except ValueError as exc:
                    raise ModelRetry(str(exc)) from exc
            effective_timeout = min(args.timeout_seconds, self._max_command_timeout_seconds)
            raw_res = await session.run_command(
                args.command,
                cwd=cwd_path,
                timeout_seconds=effective_timeout,
            )
            stdout, out_trunc = truncate_text(raw_res.stdout, self._max_output_chars)
            stderr, err_trunc = truncate_text(raw_res.stderr, self._max_output_chars)
            return CommandResult(
                exit_code=raw_res.exit_code,
                status=raw_res.status,
                stdout=stdout,
                stderr=stderr,
                stdout_truncated=raw_res.stdout_truncated or out_trunc,
                stderr_truncated=raw_res.stderr_truncated or err_trunc,
                execution_id=raw_res.execution_id,
            )

        if name == f'{prefix}read_file':
            args_read = _READ_FILE_ADAPTER.validate_python(tool_args)
            try:
                safe_path = validate_sandbox_path(args_read.path)
            except ValueError as exc:
                raise ModelRetry(str(exc)) from exc
            raw_bytes = await session.read_file(safe_path)
            decoded = raw_bytes.decode('utf-8', errors='replace')
            content, truncated = truncate_text(decoded, self._max_output_chars)
            return FileReadResult(
                path=str(safe_path),
                content=content,
                truncated=truncated,
                bytes_read=len(raw_bytes),
            )

        if name == f'{prefix}write_file':
            args_write = _WRITE_FILE_ADAPTER.validate_python(tool_args)
            try:
                safe_path = validate_sandbox_path(args_write.path)
            except ValueError as exc:
                raise ModelRetry(str(exc)) from exc
            encoded = args_write.content.encode('utf-8')
            await session.write_file(safe_path, encoded)
            return FileWriteResult(path=str(safe_path), bytes_written=len(encoded))

        if self._allow_snapshots and name == f'{prefix}create_snapshot':
            args_snap = _CREATE_SNAPSHOT_ADAPTER.validate_python(tool_args)
            return await session.create_snapshot(name=args_snap.name)

        raise UserError(f'Unknown AgentBoxToolset tool: {name!r}')
