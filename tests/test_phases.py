"""Phase status events (``thinking`` / ``content``), the thinking sink closing
when the answer starts, and a vanished thinking reader not failing the call."""

from __future__ import annotations

import io
from collections.abc import Callable
from pathlib import Path

from llmkit.bridge import ChatRequest, Provider
from llmkit.bridge.bridge import _Emitter, _run_chat
from llmkit.bridge.stream import StreamSplitter


def _run(
    tmp_path: Path, producer: Callable[[_Emitter], None]
) -> tuple[int, list[str], str, str]:
    content, thinking, status = (
        tmp_path / "content",
        tmp_path / "thinking",
        tmp_path / "status",
    )
    status.touch()  # opened without O_CREAT: callers pre-create (or mkfifo) it
    rc = _run_chat(
        Provider(),
        ChatRequest(user="hi"),
        str(content),
        str(thinking),
        str(status),
        lambda _p, _r, em: producer(em),
    )
    return (
        rc,
        status.read_text().split(),
        content.read_text(),
        thinking.read_text(),
    )


def test_reasoning_then_content(tmp_path: Path) -> None:
    def producer(em: _Emitter) -> None:
        em.feed_reasoning("let me think")
        em.feed_content("answer")
        # Thinking that arrives after the answer started is dropped: the
        # sink has already been closed.
        em.feed_reasoning(" more")
        em.feed_content(" done")

    rc, events, content, thinking = _run(tmp_path, producer)
    assert rc == 0
    assert events == ["phases", "streaming", "thinking", "content", "complete"]
    assert content == "answer done"
    assert thinking == "let me think"


def test_content_only_has_no_thinking_event(tmp_path: Path) -> None:
    rc, events, content, thinking = _run(
        tmp_path, lambda em: em.feed_content("just the answer")
    )
    assert rc == 0
    assert events == ["phases", "streaming", "content", "complete"]
    assert content == "just the answer"
    assert thinking == ""


def test_think_tags_split_across_chunks(tmp_path: Path) -> None:
    def producer(em: _Emitter) -> None:
        # Leading whitespace and a partial opener must not count as answer.
        for chunk in ["\n<thi", "nk>pondering</th", "ink>\n\nthe answer"]:
            em.feed_content(chunk)

    rc, events, content, thinking = _run(tmp_path, producer)
    assert rc == 0
    assert events == ["phases", "streaming", "thinking", "content", "complete"]
    assert content.strip() == "the answer"
    assert thinking == "pondering"


class _ClosedPipe(io.StringIO):
    def write(self, s: str) -> int:
        raise BrokenPipeError


def test_broken_thinking_pipe_is_not_fatal() -> None:
    out = io.StringIO()
    phases: list[str] = []
    sp = StreamSplitter(out, _ClosedPipe(), phases.append)
    sp.feed_reasoning_delta("lost")
    sp.feed_reasoning_delta("also lost")
    sp.feed_content_delta("kept")
    sp.finish()
    assert out.getvalue() == "kept"
    assert phases == ["thinking", "content"]


def test_inline_mode_keeps_thinking_in_content() -> None:
    out = io.StringIO()
    phases: list[str] = []
    sp = StreamSplitter(out, "inline", phases.append)
    sp.feed_reasoning_delta("hmm")
    sp.end_thinking()  # no-op inline
    sp.feed_content_delta("ok")
    sp.finish()
    assert out.getvalue() == "\nhmm\n\nok"
    assert phases == ["thinking", "content"]
