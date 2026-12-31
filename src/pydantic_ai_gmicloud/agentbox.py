"""Optional PydanticAI ``AbstractToolset`` backed by GMI Sandbox SDK (AgentBox)."""

from __future__ import annotations

import contextlib
import functools
import importlib
import sys
import time
from collections.abc import Awaitable, Callable, Mapping
from dataclasses import dataclass
from typing import Annotated, Any, Literal, NewType, NotRequired, Protocol, Self, TypeAlias, Unpack, cast
from urllib.parse import unquote

import anyio
from pydantic import (
    AfterValidator,
    BaseModel,
    ConfigDict,
    Field,
    SecretStr,
    StringConstraints,
    TypeAdapter,
    ValidationError,
    field_validator,
)
from pydantic_ai import RunContext
from pydantic_ai.exceptions import ModelRetry, UserError
from pydantic_ai.tools import ToolDefinition
from pydantic_ai.toolsets import AbstractToolset, ToolsetTool
from pydantic_ai.toolsets.abstract import SchemaValidatorProt
from typing_extensions import TypedDict

from ._config import contains_control_chars, resolve_secret, validate_header_value, validate_http_base_url

SandboxPath = NewType('SandboxPath', str)
LifecycleState: TypeAlias = Literal['uninitialized', 'connected', 'closed']
NonEmptyStr: TypeAlias = Annotated[str, StringConstraints(strip_whitespace=True, min_length=1)]

_INSTALL_HINT = (
    'The optional `gmi-sandbox-sdk` package is required for `AgentBoxToolset`. '
    'Install it with: pip install "pydantic-ai-gmicloud[agentbox] @ '
    'git+https://github.com/Ashish-Soni08/pydantic-ai-gmicloud.git"'
)
_SYNC_WAIT_CAP_SECONDS = 25
_WAIT_GRACE_SECONDS = 5.0
_MAX_UNQUOTE_DEPTH = 5
_RECOVERABLE_SDK_ERROR_NAMES: tuple[str, ...] = (
    'NotFoundError',
    'BadRequestError',
    'RequestTooLargeError',
    'PermissionDeniedError',
    'WaitTimeoutError',
)


def require_agentbox_sdk() -> Any:
    """Import and return ``sandbox_sdk``, raising a helpful ``ImportError`` if missing."""
    try:
        return importlib.import_module('sandbox_sdk')
    except ImportError as exc:
        raise ImportError(_INSTALL_HINT) from exc


def _check_path_invariants(candidate: str, *, original: str) -> None:
    if contains_control_chars(candidate):
        raise ValueError('Sandbox path must not contain control characters.')
    if '\\' in candidate:
        raise ValueError('Sandbox path must use forward slashes (`/`).')
    if not candidate.startswith('/'):
        raise ValueError(f'Sandbox path must be absolute (start with `/`): {original!r}')
    if any(seg in ('.', '..') for seg in candidate.split('/')):
        raise ValueError(f'Sandbox path must not contain traversal segments (`.` or `..`): {original!r}')


def validate_sandbox_path(path: str) -> SandboxPath:
    """Validate that ``path`` is an absolute sandbox path free of traversal segments."""
    if not path or not path.strip():
        raise ValueError('Sandbox path must be a non-empty absolute path.')
    current = path
    _check_path_invariants(current, original=path)
    for _ in range(_MAX_UNQUOTE_DEPTH):
        decoded = unquote(current)
        if decoded == current:
            return SandboxPath(path)
        current = decoded
        _check_path_invariants(current, original=path)
    if unquote(current) != current:
        raise ValueError(f'Sandbox path contains excessive percent-encoding: {path!r}')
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
            if contains_control_chars(stripped):
                raise ValueError('Egress allowlist entries must not contain control characters.')
            cleaned.append(stripped)
        return tuple(cleaned)


class _ProvisionedSource(BaseModel):
    model_config = ConfigDict(frozen=True)

    idc_name: str | None = None
    timeout: int = Field(default=300, ge=1, le=86400)
    env_vars: dict[str, str] | None = None
    egress: EgressPolicy | None = None

    @field_validator('env_vars')
    @classmethod
    def _copy_env_vars(cls, value: Mapping[str, str] | None) -> dict[str, str] | None:
        return dict(value) if value is not None else None


class TemplateSource(_ProvisionedSource):
    """Create a fresh sandbox from a GMI Cloud template."""

    kind: Literal['template'] = 'template'
    template_id: NonEmptyStr


class SnapshotSource(_ProvisionedSource):
    """Create a fresh sandbox from a GMI Cloud snapshot."""

    kind: Literal['snapshot'] = 'snapshot'
    snapshot_id: NonEmptyStr


class ExistingSandboxSource(BaseModel):
    """Attach to an already-running GMI Cloud sandbox by ID."""

    model_config = ConfigDict(frozen=True)

    kind: Literal['existing'] = 'existing'
    sandbox_id: NonEmptyStr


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

_ValidatedSandboxPath: TypeAlias = Annotated[str, Field(min_length=1), AfterValidator(validate_sandbox_path)]


class _RunCommandArgs(TypedDict):
    command: Annotated[str, Field(min_length=1, description='Shell command to execute inside the sandbox.')]
    cwd: NotRequired[
        Annotated[
            _ValidatedSandboxPath | None,
            Field(default=None, description='Optional absolute working directory inside the sandbox.'),
        ]
    ]
    timeout_seconds: NotRequired[
        Annotated[
            int,
            Field(default=25, ge=1, le=3600, description='Maximum command execution time in seconds.'),
        ]
    ]


class _ReadFileArgs(TypedDict):
    path: Annotated[_ValidatedSandboxPath, Field(description='Absolute path inside the sandbox to read.')]


class _WriteFileArgs(TypedDict):
    path: Annotated[_ValidatedSandboxPath, Field(description='Absolute path inside the sandbox to write.')]
    content: Annotated[str, Field(description='UTF-8 text content to write to the file.')]


class _CreateSnapshotArgs(TypedDict):
    name: NotRequired[Annotated[str | None, Field(default=None, description='Optional human-readable snapshot name.')]]


class _ToolsetOptions(TypedDict, total=False):
    api_key: str | SecretStr | None
    base_url: str | None
    auto_delete: bool
    max_output_chars: int
    max_command_timeout_seconds: int
    allow_snapshots: bool
    tool_prefix: str
    id: str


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
        started = time.monotonic()
        use_sync_wait = timeout_seconds <= _SYNC_WAIT_CAP_SECONDS
        execution = await self._sandbox.commands.run(
            command,
            cwd=str(cwd) if cwd is not None else None,
            wait=use_sync_wait,
            wait_timeout_seconds=timeout_seconds if use_sync_wait else None,
            execution_timeout_seconds=timeout_seconds,
        )
        remaining = max(0.0, float(timeout_seconds) - (time.monotonic() - started))
        await execution.wait(timeout=remaining + _WAIT_GRACE_SECONDS)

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
        try:
            snap_id = getattr(snapshot, 'snapshot_id', None)
        except KeyError:
            snap_id = None
        if not snap_id:
            try:
                snap_id = getattr(snapshot, 'id', None)
            except KeyError:
                snap_id = None
        if not isinstance(snap_id, str) or not snap_id.strip():
            raise RuntimeError('GMI Sandbox SDK returned a snapshot without a valid `snapshot_id`.')
        snap_name = getattr(snapshot, 'name', None) or name
        snap_status = _status_to_str(getattr(snapshot, 'status', None))
        return SnapshotResult(
            snapshot_id=snap_id.strip(),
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


def _recoverable_sdk_error_types() -> tuple[type[Exception], ...]:
    sdk = sys.modules.get('sandbox_sdk')
    if sdk is None:
        return ()
    return tuple(
        cls
        for name in _RECOVERABLE_SDK_ERROR_NAMES
        if isinstance((cls := getattr(sdk, name, None)), type) and issubclass(cls, Exception)
    )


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
            case TemplateSource() | SnapshotSource():
                create_kwargs: dict[str, Any] = {
                    'idc_name': source.idc_name,
                    'timeout': source.timeout,
                    'env_vars': dict(source.env_vars) if source.env_vars is not None else None,
                }
                if isinstance(source, TemplateSource):
                    create_kwargs['template_id'] = source.template_id
                else:
                    create_kwargs['snapshot_id'] = source.snapshot_id
                if source.egress is not None:
                    create_kwargs['egress_control'] = True
                    create_kwargs['egress'] = {
                        'allowed_hostnames': list(source.egress.allowed_hostnames),
                        'allowed_cidrs': list(source.egress.allowed_cidrs),
                    }
                sandbox = await client.sandboxes.create(**create_kwargs)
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


_ToolHandler: TypeAlias = Callable[['AgentBoxToolset', SandboxSessionProtocol, dict[str, Any]], Awaitable[Any]]


@dataclass(frozen=True)
class _ToolSpec:
    name: str
    description: str
    adapter: TypeAdapter[Any]
    max_retries: int
    handler: _ToolHandler
    requires_snapshots: bool = False


async def _handle_run_command(
    toolset: AgentBoxToolset,
    session: SandboxSessionProtocol,
    args: dict[str, Any],
) -> CommandResult:
    raw_cwd = args.get('cwd')
    cwd_path = SandboxPath(raw_cwd) if isinstance(raw_cwd, str) else None
    requested_timeout = int(args.get('timeout_seconds', 25))
    effective_timeout = min(requested_timeout, toolset._max_command_timeout_seconds)  # pyright: ignore[reportPrivateUsage]
    raw_res = await session.run_command(
        str(args['command']),
        cwd=cwd_path,
        timeout_seconds=effective_timeout,
    )
    stdout, out_trunc = truncate_text(raw_res.stdout, toolset._max_output_chars)  # pyright: ignore[reportPrivateUsage]
    stderr, err_trunc = truncate_text(raw_res.stderr, toolset._max_output_chars)  # pyright: ignore[reportPrivateUsage]
    return CommandResult(
        exit_code=raw_res.exit_code,
        status=raw_res.status,
        stdout=stdout,
        stderr=stderr,
        stdout_truncated=raw_res.stdout_truncated or out_trunc,
        stderr_truncated=raw_res.stderr_truncated or err_trunc,
        execution_id=raw_res.execution_id,
    )


async def _handle_read_file(
    toolset: AgentBoxToolset,
    session: SandboxSessionProtocol,
    args: dict[str, Any],
) -> FileReadResult:
    safe_path = SandboxPath(str(args['path']))
    raw_bytes = await session.read_file(safe_path)
    decoded = raw_bytes.decode('utf-8', errors='replace')
    content, truncated = truncate_text(decoded, toolset._max_output_chars)  # pyright: ignore[reportPrivateUsage]
    return FileReadResult(
        path=str(safe_path),
        content=content,
        truncated=truncated,
        bytes_read=len(raw_bytes),
    )


async def _handle_write_file(
    toolset: AgentBoxToolset,
    session: SandboxSessionProtocol,
    args: dict[str, Any],
) -> FileWriteResult:
    del toolset
    safe_path = SandboxPath(str(args['path']))
    encoded = str(args['content']).encode('utf-8')
    await session.write_file(safe_path, encoded)
    return FileWriteResult(path=str(safe_path), bytes_written=len(encoded))


async def _handle_create_snapshot(
    toolset: AgentBoxToolset,
    session: SandboxSessionProtocol,
    args: dict[str, Any],
) -> SnapshotResult:
    del toolset
    raw_name = args.get('name')
    snap_name = str(raw_name) if raw_name is not None else None
    return await session.create_snapshot(name=snap_name)


_TOOL_SPECS: dict[str, _ToolSpec] = {
    spec.name: spec
    for spec in (
        _ToolSpec(
            name='run_command',
            description=(
                'Execute a shell command inside the isolated GMI Cloud sandbox and '
                'return exit_code, stdout, stderr, and truncation flags.'
            ),
            adapter=TypeAdapter(_RunCommandArgs),
            max_retries=2,
            handler=_handle_run_command,
        ),
        _ToolSpec(
            name='read_file',
            description='Read a UTF-8 text file at an absolute path inside the GMI Cloud sandbox.',
            adapter=TypeAdapter(_ReadFileArgs),
            max_retries=2,
            handler=_handle_read_file,
        ),
        _ToolSpec(
            name='write_file',
            description='Write UTF-8 text content to an absolute path inside the GMI Cloud sandbox.',
            adapter=TypeAdapter(_WriteFileArgs),
            max_retries=2,
            handler=_handle_write_file,
        ),
        _ToolSpec(
            name='create_snapshot',
            description='Create a durable snapshot of the current GMI Cloud sandbox filesystem.',
            adapter=TypeAdapter(_CreateSnapshotArgs),
            max_retries=1,
            handler=_handle_create_snapshot,
            requires_snapshots=True,
        ),
    )
}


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
        self._auto_delete = (not isinstance(source, ExistingSandboxSource)) if auto_delete is None else auto_delete
        self._max_output_chars = max_output_chars
        self._max_command_timeout_seconds = max_command_timeout_seconds
        self._allow_snapshots = allow_snapshots
        self._tool_prefix = tool_prefix
        self._id = id
        self._base_url = validate_http_base_url(base_url, field_name='base_url') if base_url is not None else None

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
        idc_name: str | None = None,
        timeout: int = 300,
        env_vars: dict[str, str] | None = None,
        egress: EgressPolicy | None = None,
        **options: Unpack[_ToolsetOptions],
    ) -> AgentBoxToolset:
        """Create an :class:`AgentBoxToolset` that provisions a new sandbox from ``template_id``."""
        options.setdefault('auto_delete', True)
        source = TemplateSource(
            template_id=template_id,
            idc_name=idc_name,
            timeout=timeout,
            env_vars=env_vars,
            egress=egress,
        )
        return cls(source, **options)

    @classmethod
    def from_snapshot(
        cls,
        snapshot_id: str,
        *,
        idc_name: str | None = None,
        timeout: int = 300,
        env_vars: dict[str, str] | None = None,
        egress: EgressPolicy | None = None,
        **options: Unpack[_ToolsetOptions],
    ) -> AgentBoxToolset:
        """Create an :class:`AgentBoxToolset` that provisions a new sandbox from ``snapshot_id``."""
        options.setdefault('auto_delete', True)
        source = SnapshotSource(
            snapshot_id=snapshot_id,
            idc_name=idc_name,
            timeout=timeout,
            env_vars=env_vars,
            egress=egress,
        )
        return cls(source, **options)

    @classmethod
    def from_existing(
        cls,
        sandbox_id: str,
        **options: Unpack[_ToolsetOptions],
    ) -> AgentBoxToolset:
        """Create an :class:`AgentBoxToolset` attached to an existing sandbox."""
        options.setdefault('auto_delete', False)
        return cls(ExistingSandboxSource(sandbox_id=sandbox_id), **options)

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
        cleanup_error: BaseException | None = None
        with anyio.CancelScope(shield=True):
            async with self._enter_lock:
                if self._entered_count == 0:
                    return None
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
        tools: dict[str, ToolsetTool[Any]] = {}
        for spec in _TOOL_SPECS.values():
            if spec.requires_snapshots and not self._allow_snapshots:
                continue
            full_name = f'{prefix}{spec.name}'
            tools[full_name] = ToolsetTool(
                toolset=self,
                tool_def=ToolDefinition(
                    name=full_name,
                    description=spec.description,
                    parameters_json_schema=spec.adapter.json_schema(),
                ),
                max_retries=spec.max_retries,
                args_validator=cast(SchemaValidatorProt, spec.adapter.validator),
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

        if not name.startswith(self._tool_prefix):
            raise UserError(f'Unknown AgentBoxToolset tool: {name!r}')
        spec = _TOOL_SPECS.get(name.removeprefix(self._tool_prefix))
        if spec is None or (spec.requires_snapshots and not self._allow_snapshots):
            raise UserError(f'Unknown AgentBoxToolset tool: {name!r}')

        try:
            validated_args: dict[str, Any] = spec.adapter.validate_python(tool_args)
        except ValidationError as exc:
            raise ModelRetry(str(exc)) from exc

        try:
            return await spec.handler(self, self._session, validated_args)
        except Exception as exc:
            recoverable = _recoverable_sdk_error_types()
            if recoverable and isinstance(exc, recoverable):
                raise ModelRetry(f'Sandbox tool `{name}` failed: {exc}') from exc
            raise
