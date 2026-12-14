"""The dataclass-first bridge API.

The reusable surface: callers build a :class:`~llmkit.bridge.config.Provider`
(however they like — from TOML, env, hardcoded) plus a request, and call
:func:`chat` / :func:`complete`. The flag-based CLI (:mod:`llmkit.bridge.cli`)
is just one adapter over this; it owns no logic the API doesn't.

Four adapters back :func:`chat`: the default ``openai-compatible`` HTTP path,
``anthropic`` (native Messages API), ``google`` (native Gemini API), and
``claude_code`` (Claude Agent SDK, chat-only). A "producer" pumps
reasoning/content deltas into an :class:`_Emitter`; :func:`_run_chat` owns
the sink/splitter/status lifecycle so every adapter shares identical
failure semantics. ``complete`` (FIM) remains ``openai-compatible``-only.
"""

from __future__ import annotations

import contextlib
import dataclasses
import io
import os
import sys
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any, TextIO

from .client import Deadline, build_client
from .config import Config, Provider
from .sinks import close_sink, open_target
from .stream import StreamSplitter

DEFAULT_ENDPOINT = "http://localhost:11434/v1"
DEFAULT_MAX_TOKENS = 1024
DEFAULT_TEMPERATURE = 0.2
DEFAULT_ADAPTER = "openai-compatible"

# Every transport adapter :func:`chat` can dispatch to.
ADAPTERS = ("openai-compatible", "anthropic", "google", "claude_code")

# Adapters that can serve ``complete`` (text-completion / FIM). Only the
# openai-compatible transport exposes a /v1/completions FIM endpoint; the
# native chat protocols (anthropic, google) and claude_code have no FIM
# equivalent. Kept as data so the capability is queryable — see
# :func:`adapter_supports_complete`.
_COMPLETE_ADAPTERS = frozenset({"openai-compatible"})


def adapter_supports_complete(adapter: str | None) -> bool:
    """Whether ``adapter`` (``None`` → the default) can serve ``complete`` (FIM).

    Queryable up front so a consumer can disable a FIM keybinding / widget for
    an incompatible provider or profile, instead of relying on the runtime
    rejection inside :func:`complete`."""
    return (adapter or DEFAULT_ADAPTER) in _COMPLETE_ADAPTERS


def provider_supports_complete(provider: Provider) -> bool:
    """:func:`adapter_supports_complete` for a provider's configured adapter."""
    return adapter_supports_complete(provider.adapter)


def profile_supports_complete(config: Config[Provider], profile: str, key: str) -> bool:
    """Whether the provider a ``profile``'s ``key`` (widget) selects can serve
    ``complete`` (FIM). ``False`` if the key selects no provider. Lets a
    consumer answer "is FIM available for this profile+widget?" — e.g. zsh-ai
    disabling its FIM keybind for a profile whose ``fim`` widget points at a
    chat-only provider — without constructing a request."""
    name = config.select(profile, key)
    if name is None:
        return False
    return provider_supports_complete(config.resolve(name))


@dataclass
class ChatRequest:
    """A single chat turn. ``enable_thinking`` (auto|true|false), if set,
    overrides the provider's configured value for this call.

    ``schema`` requests *structured output*: a JSON Schema the model must fill.
    Adapters enforce it natively — anthropic via a forced ``tool_use`` (the tool
    input streams as content), openai-compatible via ``response_format`` — and
    the filled JSON is what lands in the content sink, so a caller gets a
    conformant object instead of parsing free-form prose. ``schema_name`` /
    ``schema_description`` label the tool for the model. Thinking is forced off
    when a schema is set (forced tool-use and extended thinking don't combine).
    """

    user: str
    system: str | None = None
    enable_thinking: str | None = None
    schema: dict | None = None
    schema_name: str = "emit"
    schema_description: str = ""


@dataclass
class CompleteRequest:
    """A text-completion (FIM) request. ``openai-compatible`` only."""

    prompt: str
    suffix: str = ""
    stop: tuple[str, ...] = ()


def with_defaults(provider: Provider) -> Provider:
    """Fill the hard defaults a producer needs onto an otherwise-partial
    provider. Returns a base :class:`Provider` (producers read base fields
    only). Idempotent."""
    return Provider(
        model=provider.model,
        adapter=provider.adapter or DEFAULT_ADAPTER,
        endpoint=provider.endpoint or DEFAULT_ENDPOINT,
        api_key=provider.api_key,
        api_key_env=provider.api_key_env,
        max_tokens=provider.max_tokens
        if provider.max_tokens is not None
        else DEFAULT_MAX_TOKENS,
        temperature=provider.temperature
        if provider.temperature is not None
        else DEFAULT_TEMPERATURE,
        enable_thinking=provider.enable_thinking or "auto",
        stop=provider.stop,
        headers=provider.headers,
        timeout=provider.timeout,
        structured=provider.structured,
        extra=provider.extra,
    )


# ── status events ───────────────────────────────────────────────────────────
def _open_status(path: str) -> TextIO | None:
    """Open a status file (regular file OR fifo) for line-buffered writes.
    O_RDWR | O_APPEND | O_NONBLOCK so it works against either kind without
    blocking on fifo connect (and without truncating regular files).
    Returns None if disabled or open fails — status writes are best-effort."""
    if not path:
        return None
    try:
        fd = os.open(path, os.O_RDWR | os.O_APPEND | os.O_NONBLOCK)
        return os.fdopen(fd, "w", buffering=1)
    except OSError:
        return None


def _write_status(fp: TextIO | None, event: str) -> None:
    """Best-effort status line write. Never raises."""
    if fp is None:
        return
    try:
        fp.write(event + "\n")
        fp.flush()
    except OSError:
        pass


class _Emitter:
    """Routes a producer's content/reasoning deltas into the splitter and
    fires the one-shot ``streaming`` status event on the first sign of life
    from the backend (reasoning OR content). Producers call
    :meth:`signal_streaming` directly when a chunk arrives that carries
    neither."""

    def __init__(self, splitter: StreamSplitter, status_fp: TextIO | None) -> None:
        self._splitter = splitter
        self._status_fp = status_fp
        self._started = False

    def signal_streaming(self) -> None:
        if not self._started:
            _write_status(self._status_fp, "streaming")
            self._started = True

    def feed_content(self, text: str) -> None:
        if text:
            self.signal_streaming()
            self._splitter.feed_content_delta(text)

    def feed_reasoning(self, text: str) -> None:
        if text:
            self.signal_streaming()
            self._splitter.feed_reasoning_delta(text)


# A producer drives the backend and pumps deltas into the emitter. It raises
# on error (caught by _run_chat) and returns None on success.
Producer = Callable[[Provider, ChatRequest, _Emitter], None]


def _run_chat(
    provider: Provider,
    request: ChatRequest,
    content: str | TextIO,
    thinking: str,
    status_file: str,
    producer: Producer,
    errors: list[str] | None = None,
) -> int:
    """Own the sink/splitter/status lifecycle and run ``producer`` inside it.
    Shared by every adapter so the failure semantics (status events, exit
    codes, guaranteed ``splitter.finish()``) are identical. If ``errors`` is
    given, the failure reason printed to stderr is also appended to it, so an
    in-process caller can report it (see :func:`structured_result`)."""
    content_sink = open_target(content)
    if content_sink == "inline":
        msg = 'content sink cannot be "inline" (that\'s a thinking-sink mode only)'
        print(f"llmkit: {msg}", file=sys.stderr)
        if errors is not None:
            errors.append(msg)
        return 2
    thinking_sink = open_target(thinking)
    status_fp = _open_status(status_file)
    # Capability marker, written before anything else: this bridge emits the
    # phase events below. A consumer that never sees it is talking to an older
    # bridge and can only key off ``streaming`` (which fires on ANY first
    # chunk — often a role-only or message-start chunk, long before text).
    _write_status(status_fp, "phases")

    # Phase events: ``thinking`` on the first reasoning text, ``content`` on
    # the first answer text (each after ``streaming``, at most once). The
    # answer starting means thinking is over, so the dedicated thinking sink
    # is closed right then rather than at exit: a reader on a fifo (e.g. a
    # live thinking viewer) sees EOF as soon as the answer begins instead of
    # sitting open — empty, when the model sent no thinking — until the whole
    # answer has been generated.
    def on_phase(phase: str) -> None:
        nonlocal thinking_sink
        _write_status(status_fp, phase)
        if phase == "content" and thinking_sink != "inline":
            splitter.end_thinking()
            close_sink(thinking_sink)
            thinking_sink = None

    splitter = StreamSplitter(content_sink, thinking_sink, on_phase)
    emitter = _Emitter(splitter, status_fp)

    rc = 0
    try:
        producer(provider, request, emitter)
        _write_status(status_fp, "complete")
    except KeyboardInterrupt:
        _write_status(status_fp, "interrupted")
        if errors is not None:
            errors.append("interrupted")
        rc = 130
    except Exception as e:
        _write_status(status_fp, "error")
        print(f"llmkit: {e}", file=sys.stderr)
        if errors is not None:
            errors.append(str(e))
        rc = 1
    finally:
        # ALWAYS flush — interrupts and exceptions still get the close wrap
        # emitted, so downstream readers see a complete document.
        with contextlib.suppress(Exception):
            splitter.finish()
        close_sink(content_sink)
        close_sink(thinking_sink)
        if status_fp is not None:
            with contextlib.suppress(OSError):
                status_fp.close()
    return rc


def chat(
    provider: Provider,
    request: ChatRequest,
    *,
    content: str | TextIO = "-",
    thinking: str = "none",
    status_file: str = "",
) -> int:
    """Run one chat turn. ``content`` / ``thinking`` are sink specs (``-``,
    a path, ``none``, or — for thinking — ``inline``); ``content`` may also be an
    already-open writable stream for in-process capture (see :func:`chat_to_str`).
    ``status_file`` is an optional file/fifo path for status lines:
    ``phases`` (capability marker, first), ``streaming`` (first sign of life),
    then ``thinking`` / ``content`` (first
    reasoning / answer text, each at most once; ``content`` also closes the
    thinking sink), then one of ``complete`` / ``error`` / ``interrupted``.

    Adapter is chosen from ``provider.adapter``. The request's
    ``enable_thinking`` overrides the provider's configured value."""
    return _chat(provider, request, content, thinking, status_file)


def _chat(
    provider: Provider,
    request: ChatRequest,
    content: str | TextIO,
    thinking: str,
    status_file: str,
    errors: list[str] | None = None,
) -> int:
    """:func:`chat`, optionally collecting the failure reason into ``errors``."""
    provider = with_defaults(provider)
    eff_thinking = request.enable_thinking or provider.enable_thinking or "auto"
    provider = dataclasses.replace(provider, enable_thinking=eff_thinking)

    # Adapters are imported lazily so the default openai path (and --help) never
    # pays for an optional dependency that may not be installed.
    producer: Producer
    if provider.adapter == "claude_code":
        from .adapters.claude_code import stream_claude_code

        producer = stream_claude_code
    elif provider.adapter == "anthropic":
        from .adapters.anthropic import stream_anthropic

        producer = stream_anthropic
    elif provider.adapter == "google":
        from .adapters.google import stream_google

        producer = stream_google
    else:
        from .adapters.openai import stream_openai

        producer = stream_openai
    return _run_chat(
        provider, request, content, thinking, status_file, producer, errors
    )


class _StrSink(io.StringIO):
    """A ``StringIO`` whose ``close()`` is a no-op, so ``_run_chat``'s
    finally-block close leaves the buffer readable — :func:`chat_to_str` reads
    ``getvalue()`` after the run returns."""

    def close(self) -> None:  # noqa: D401 — intentional no-op
        pass


def chat_to_str(
    provider: Provider,
    request: ChatRequest,
    *,
    thinking: str = "none",
    status_file: str = "",
) -> tuple[int, str]:
    """Run one chat turn and return ``(exit_code, content)`` in-process — the
    content stream is captured to a string, no temp file. Failure semantics match
    :func:`chat` (non-zero code on error); the partial content captured so far is
    still returned."""
    sink = _StrSink()
    code = _chat(provider, request, sink, thinking, status_file)
    return code, sink.getvalue()


@dataclass
class StructuredResult:
    """The outcome of :func:`structured_result`.

    ``code`` is the exit code (``0`` success, ``1`` failure, ``130``
    interrupted, ``2`` usage error). ``data`` is the schema-conformant object,
    ``None`` unless ``code == 0``. ``reason`` is the failure text llmkit also
    prints to stderr (``None`` on success). ``bad_reply`` is ``True`` only when
    the call completed but the reply had no usable JSON or didn't fit the
    schema — worth a retry — as opposed to a failed call (auth, endpoint,
    timeout), which isn't."""

    code: int
    data: Any = None
    reason: str | None = None
    bad_reply: bool = False

    @property
    def ok(self) -> bool:
        return self.code == 0


def chat_structured(
    provider: Provider,
    request: ChatRequest,
    *,
    status_file: str = "",
) -> tuple[int, Any]:
    """Structured output: for a ``request`` carrying a ``schema``, capture the
    model's schema-filled JSON and return ``(exit_code, parsed)``. A non-zero
    code always comes with ``None``, and ``0`` always comes with an object that
    fits the schema: a reply with no usable JSON is a failure (code 1, reason
    on stderr), never a silent success. The reply is parsed leniently (see
    :mod:`llmkit.bridge.structured`) because an openai-compatible server may
    ignore ``response_format`` and answer in fenced prose. Thinking is off
    (forced tool-use excludes it). Use :func:`structured_result` to get the
    failure reason back instead of only on stderr."""
    result = _structured(provider, request, status_file, catch=False)
    return result.code, result.data


def structured_result(
    provider: Provider,
    request: ChatRequest,
    *,
    status_file: str = "",
) -> StructuredResult:
    """:func:`chat_structured`, returning a :class:`StructuredResult` that
    carries the failure ``reason`` and whether it was a ``bad_reply``. Prints
    the same stderr lines as :func:`chat_structured`. Never raises for a failed
    call (an exception from the claude_code adapter becomes ``code=1``);
    safe to call concurrently from threads."""
    return _structured(provider, request, status_file, catch=True)


def _structured(
    provider: Provider, request: ChatRequest, status_file: str, *, catch: bool
) -> StructuredResult:
    from .structured import StructuredOutputError, conform, parse_structured

    def bad(e: StructuredOutputError) -> StructuredResult:
        print(f"llmkit: structured output: {e}", file=sys.stderr)
        return StructuredResult(1, None, str(e), bad_reply=True)

    # claude_code enforces the schema via the SDK's native output_format and returns
    # a parsed object in ResultMessage.structured_output — no text round-trip.
    if provider.adapter == "claude_code":
        from .adapters.claude_code import structured_claude_code

        errors: list[str] = []
        try:
            code, data = structured_claude_code(
                with_defaults(provider), request, errors=errors
            )
        except Exception as e:
            if not catch:
                raise
            print(f"llmkit: {e}", file=sys.stderr)
            return StructuredResult(1, None, str(e))
        if code != 0:
            return StructuredResult(code, None, errors[0] if errors else None)
        try:
            if data is None:
                raise StructuredOutputError("the CLI returned no structured_output")
            return StructuredResult(0, conform(data, request.schema))
        except StructuredOutputError as e:
            return bad(e)

    errors = []
    sink = _StrSink()
    code = _chat(provider, request, sink, "none", status_file, errors)
    if code != 0:
        return StructuredResult(code, None, errors[0] if errors else None)
    try:
        return StructuredResult(0, parse_structured(sink.getvalue(), request.schema))
    except StructuredOutputError as e:
        return bad(e)


def complete(
    provider: Provider,
    request: CompleteRequest,
    *,
    out: TextIO | None = None,
) -> int:
    """Run a text-completion (FIM) request, streaming text to ``out``
    (default stdout). ``openai-compatible`` only."""
    sink = out if out is not None else sys.stdout
    provider = with_defaults(provider)
    if not provider_supports_complete(provider):
        print(
            f"llmkit: FIM (complete) supports only the openai-compatible "
            f"adapter, not '{provider.adapter}'. Point the provider at an "
            f"openai-compatible backend. (Query "
            f"llmkit.bridge.adapter_supports_complete to gate this up front.)",
            file=sys.stderr,
        )
        return 2

    client = build_client(provider)
    kwargs: dict[str, Any] = {
        "model": provider.model,
        "prompt": request.prompt,
        "max_tokens": provider.max_tokens,
        "temperature": provider.temperature,
    }
    if request.suffix:
        kwargs["suffix"] = request.suffix
    if request.stop:
        kwargs["stop"] = list(request.stop)
    kwargs["stream"] = True
    deadline = Deadline(provider.timeout)
    try:
        for chunk in client.completions.create(**kwargs):
            deadline.check()
            t = chunk.choices[0].text if chunk.choices else ""
            if t:
                sink.write(t)
                sink.flush()
    except KeyboardInterrupt:
        return 130
    except Exception as e:
        print(f"llmkit: {e}", file=sys.stderr)
        return 1
    return 0
