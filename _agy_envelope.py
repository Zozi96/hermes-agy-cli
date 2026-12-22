"""Leaked Antigravity prompt-envelope stripping for the agy ACP client.

Holds the envelope detectors/strippers and ``_LiveParts``, the incremental
streaming filter that holds back possible envelope and tool markup until it
resolves. Depends only on :mod:`._agy_toolcalls` (downward), never on the
client module. ``agy_acp_client`` re-exports every name defined here, so
existing imports and ``agy_acp_client.<name>`` patch targets keep resolving
through the facade.
"""

from __future__ import annotations

import logging
import re
from typing import Any

from ._agy_toolcalls import (
    _BARE_TOOL_HEAD,
    _MAX_PENDING_WS,
    _TOOL_MARK,
    _XML_CLOSE,
    _XML_OPEN,
    _bare_tool_state,
    _first_tool_match_pos,
    _nonce_marks,
    _scan_bare_tool_calls,
    _scan_xml_tool_calls,
    _skip_spaces,
    _xml_tool_state,
)

# Same logger the facade has always used, so log routing/filtering is unchanged
# (this module's records were emitted under the client's logger name before the split).
logger = logging.getLogger(__name__.replace("_agy_envelope", "agy_acp_client"))

# Reply text about the model's own output rules ("Empty! Wait — make sure I don't output extra
# prose after `<tool_call>…`") is a thought that escaped the thought channel. Keep the pattern
# anchored to self-talk phrasing so technical replies mentioning `tool_calls` or "system prompt"
# are never diverted mid-answer.
_SELF_TALK = re.compile(
    r"(?i)(?:empty!\s*wait\b|wait\s*[—–-]\s*(?:make sure|i\s+(?:should|must|need|shouldn't|don't)|"
    r"no,|don't output|do not output)|(?:don't|do not|must not|shouldn't|avoid)\s+output\s+extra\s+prose|"
    r"extra prose\s+(?:after|before)\s+`?<tool_call|designated\s+(?:execution|formatting)\s+(?:rules?|format|mode))")
_ENVELOPE_CLOSE_USER = "</USER_REQUEST>"
_ENVELOPE_OPEN_USER = "<USER_REQUEST>"
_ENVELOPE_BLOCKS = (
    ("<ADDITIONAL_METADATA>", "</ADDITIONAL_METADATA>"),
    ("<USER_SETTINGS_CHANGE>", "</USER_SETTINGS_CHANGE>"),
)
_ENVELOPE_ECHO_PREFIXES = (
    "Continue the same Hermes ",
    "[agy-cli: ",
    "Your previous reply produced no tool call Hermes could run:",
)
_MAX_ENVELOPE_CHARS = 2048
# How a reply that runs on past its tool calls begins the next round: this plugin's own prompt text,
# or a tool result, which only Hermes writes.
_MADE_UP_ROUND = re.compile(
    _ENVELOPE_OPEN_USER + r"\s{0,16}(?:" + "|".join(map(re.escape, _ENVELOPE_ECHO_PREFIXES))
    + r")|Tool:[ \t]{0,8}\r?\n[ \t]{0,8}Result of Hermes tool ")
_MADE_UP_ROUND_CHARS = 128  # more than the longest match


_ENVELOPE_LOCAL_TIME = "The current local time is:"
_ENV_NONE = ("none", 0, False, False)
_ENV_PREFIX = ("prefix", 0, False, False)
# A line start where a leaked envelope may begin mid-reply (or a line still being written).
_ENVELOPE_LINE = re.compile(r"\n[ \t]*(?=[<u]|\Z)")


def _envelope_at(text: str, start: int = 0) -> tuple[str, int, bool, bool]:
    """Classify an Antigravity prompt envelope at ``text[start:]`` (after whitespace).

    Returns ``('match', end, closed, strong)``, ``('prefix', 0, False, False)`` or
    ``('none', 0, False, False)``. *closed*: the block ended at its own closing tag rather than
    being cut off by a tool call. *strong*: unmistakably agy's wrapper (metadata carrying the
    local time, or a request echoing a chat-template ``user`` line or this plugin's own prompt
    text), not a tag a reply merely shows.
    """
    idx = _skip_spaces(text, start)
    if idx == len(text):
        return _ENV_PREFIX if idx - start <= _MAX_PENDING_WS else _ENV_NONE
    if text[idx] not in ("<", "u"):
        return _ENV_NONE
    rest = len(text) - idx
    limit = idx + _MAX_ENVELOPE_CHARS
    if text.startswith(_ENVELOPE_CLOSE_USER, idx):
        return ("match", idx + len(_ENVELOPE_CLOSE_USER), True, False)
    if rest < len(_ENVELOPE_CLOSE_USER) and _ENVELOPE_CLOSE_USER.startswith(text[idx:]):
        return _ENV_PREFIX
    for open_tag, close_tag in _ENVELOPE_BLOCKS:
        if text.startswith(open_tag, idx):
            body_start = idx + len(open_tag)
            metadata = open_tag == "<ADDITIONAL_METADATA>"
            close_pos = text.find(close_tag, body_start, limit)
            if close_pos >= 0:
                return ("match", close_pos + len(close_tag), True,
                        metadata and _ENVELOPE_LOCAL_TIME in text[body_start:close_pos])
            tool_pos = _first_tool_match_pos(text, body_start, limit + 1)
            if tool_pos >= 0:
                return ("match", tool_pos, False, metadata and _ENVELOPE_LOCAL_TIME in text[body_start:tool_pos])
            return _ENV_PREFIX if rest <= _MAX_ENVELOPE_CHARS else _ENV_NONE
        if rest < len(open_tag) and open_tag.startswith(text[idx:]):
            return _ENV_PREFIX
    u = idx
    had_user = False
    if text.startswith("user", u):
        after = u + 4
        if after == len(text):
            return _ENV_PREFIX
        if text[after] in ("\r", "\n"):
            next_u = _skip_spaces(text, after)
            if next_u - after > _MAX_PENDING_WS:
                return _ENV_NONE
            if next_u == len(text):
                return _ENV_PREFIX
            u = next_u
            had_user = True
        else:
            return _ENV_NONE
    elif text[u] == "u":
        return _ENV_PREFIX if "user".startswith(text[u:]) else _ENV_NONE
    if text.startswith(_ENVELOPE_OPEN_USER, u):
        body_start = u + len(_ENVELOPE_OPEN_USER)
        echo = text.startswith(_ENVELOPE_ECHO_PREFIXES, _skip_spaces(text, body_start))
        close_pos = text.find(_ENVELOPE_CLOSE_USER, body_start, limit)
        if close_pos >= 0:
            return ("match", close_pos + len(_ENVELOPE_CLOSE_USER), True, had_user or echo)
        tool_pos = _first_tool_match_pos(text, body_start, limit + 1)
        if tool_pos >= 0 and (had_user or echo):
            return ("match", tool_pos, False, True)
        return _ENV_PREFIX if rest <= _MAX_ENVELOPE_CHARS else _ENV_NONE
    if len(text) - u < len(_ENVELOPE_OPEN_USER) and _ENVELOPE_OPEN_USER.startswith(text[u:]):
        return _ENV_PREFIX
    return _ENV_NONE


def _envelope_run(text: str, start: int, *, leading: bool) -> tuple[str, int, bool]:
    """Consecutive envelopes at ``text[start:]``: ``('match', end, cut)``, ``('prefix', tail, False)``
    or ``('none', 0, False)``.

    At the head of the reply any envelope counts; mid-reply the run must hold a strong one (see
    :func:`_envelope_at`), so prose that only shows the tags stays. *cut*: a block did not reach
    its closing tag, so reply text may be missing. *tail*: where the unresolved part of a held
    run starts (after any weak blocks already matched), for the end-of-reply check. A mid-reply
    run is held back ('prefix') only within ``_MAX_ENVELOPE_CHARS``, the window already used for
    a leading envelope.
    """
    pos, matched, strong, cut = start, False, False, False
    while True:
        state, end, closed, is_strong = _envelope_at(text, pos)
        if state == "match":
            matched, strong, cut, pos = True, strong or is_strong, cut or not closed, end
            continue
        if matched and (leading or strong):
            return ("match", pos, cut)
        if state == "prefix" and (not matched or len(text) - start <= _MAX_ENVELOPE_CHARS):
            return ("prefix", pos, False)
        return ("none", 0, False)


def _is_unclosed_envelope_at_eof(text: str, *, after_envelope: bool = False) -> bool:
    stripped = text.lstrip()
    if not stripped:
        return after_envelope
    if stripped.startswith("<ADDITIONAL_METADATA>") and (after_envelope or _ENVELOPE_LOCAL_TIME in stripped):
        return True
    if stripped.startswith("<USER_SETTINGS_CHANGE>") and after_envelope:
        return True
    rest = stripped
    if rest.startswith("user"):
        after = 4
        if after < len(rest) and rest[after] in ("\r", "\n"):
            rest = rest[after:].lstrip()
        else:
            return False
    if rest.startswith(_ENVELOPE_OPEN_USER):
        body = rest[len(_ENVELOPE_OPEN_USER):].lstrip()
        if body.startswith(_ENVELOPE_ECHO_PREFIXES):
            return True
    return False


def _fence_count(text: str, count: int = 0, run: int = 0, start: int = 0, end: int | None = None) -> tuple[int, int]:
    """``(fences, trailing backtick run)`` after ``text[start:end]``, continuing from *count* and
    *run*; fences are counted like ``str.count("```")`` over the whole text, so the parity says
    whether a position is inside a code fence even when the text arrives in pieces."""
    stop = len(text) if end is None else end
    if start >= stop:
        return count, run
    if text.find("`", start, stop) < 0:
        return count, 0
    for i in range(start, stop):
        if text[i] == "`":
            run += 1
            if run % 3 == 0:
                count += 1
        else:
            run = 0
    return count, run


def _strip_leaked_envelopes(text: str) -> tuple[str, bool, bool]:
    """Remove leaked Antigravity prompt envelopes from a whole reply: ``(text, stripped, cut)``.

    Envelopes count at the head of the reply and, mid-reply, at a line start outside a code
    fence (see :func:`_envelope_run`). *cut* reports one that did not close, so the reply may be
    missing text; a cleanly closed envelope is removed and leaves the reply intact.
    """
    if not text:
        return ("", False, False)
    kept: list[str] = []
    has_kept = False
    pos = cand = 0
    stripped = cut = after = False
    fences = run = counted = 0
    while cand >= 0:
        leading = not has_kept and not text[pos:cand].strip()
        fences, run = _fence_count(text, fences, run, counted, cand)
        counted = cand
        if leading or after or fences % 2 == 0:
            state, end, run_cut = _envelope_run(text, cand, leading=leading)
            if state == "match":
                piece = text[pos:cand]
                kept.append(piece)
                has_kept = has_kept or bool(piece.strip())
                stripped, cut, after = True, cut or run_cut, True
                pos = cand = counted = _skip_spaces(text, end)
                run = 0
                continue
            eof_ok = leading or (len(text) - cand <= _MAX_ENVELOPE_CHARS and (state == "prefix" or after))
            tail = end if state == "prefix" else cand
            if eof_ok and _is_unclosed_envelope_at_eof(text[tail:], after_envelope=after):
                kept.append(text[pos:cand])
                stripped, cut = True, cut or bool(text[cand:].strip())
                pos = len(text)
                break
        after = False
        match = _ENVELOPE_LINE.search(text, cand)
        cand = match.start() + 1 if match is not None and match.start() + 1 < len(text) else -1
    kept.append(text[pos:])
    result = "".join(kept)
    return (result.strip() if stripped else result, stripped, cut)


def _strip_leaked_envelope(text: str) -> tuple[str, bool]:
    """:func:`_strip_leaked_envelopes` without the *cut* flag."""
    result, stripped, _ = _strip_leaked_envelopes(text)
    return result, stripped


def _made_up_round_start(text: str, nonces: tuple[str, ...], pos: int = 0, fences: int = 0) -> int:
    """Where the model's own round ends and it starts writing the next one, or -1; looks from *pos* on.

    After its tool calls a model may not stop: it writes the prompt that would follow, results for the
    calls it just made, and more calls and an answer built on them. None of that happened, so the reply
    ends at its last call before that point. Only a call with one of this session's *nonces* counts: with
    none before it, the text is a leaked envelope (the real calls still follow) or an example the reply
    shows, as is one inside a code fence. *fences*: how many the reply had before *text*.
    """
    for match in _MADE_UP_ROUND.finditer(text, pos):
        head = text[:match.start()]
        if not _nonce_marks(head, nonces):
            continue
        scan = _scan_xml_tool_calls
        _, spans, _, ignored = scan(head)
        if not spans:
            scan = _scan_bare_tool_calls
            _, spans, _ = scan(head, skip_spans=ignored)
        own = [end for start, end in spans if _nonce_marks(head[start:end], nonces)]
        if not own:
            continue
        start, end = spans[-1]
        if head[max(head.rfind("\n") + 1, end):].strip():
            continue  # neither at a line start nor right behind the call
        if end == len(head) and not head.endswith(_XML_CLOSE) and not scan(head[start:])[0]:
            continue  # inside a call still being written: this is its argument text
        prose = list(zip([0, *(end for _, end in spans)], [*(start for start, _ in spans), len(head)]))
        # Shown in a code fence, unless that fence opened before the call and simply never closed.
        if (any(head.count("```", *gap) for gap in prose if gap[0] >= own[-1])
                and (fences + sum(head.count("```", *gap) for gap in prose)) % 2):
            continue
        return end
    return -1


class _ReplyParts(list):
    """Chunks of a reply. Calls *on_made_up_round* once, as soon as the model starts to write the next
    round itself; *cut* is then where its own round ends (see :func:`_made_up_round_start`)."""

    def __init__(self, nonces: tuple[str, ...] = (), on_made_up_round: Any = None):
        super().__init__()
        self.nonces = nonces
        self.on_made_up_round = on_made_up_round
        self.cut = -1
        self._fences = 0
        self._tail = ""  # the end of the reply that no match has used yet

    def append(self, text: str) -> None:
        super().append(text)
        if not self.nonces or self.cut >= 0:
            return
        window = self._tail + text
        used = max((match.end() for match in _MADE_UP_ROUND.finditer(window)), default=0)
        self._tail = window[max(used, len(window) - _MADE_UP_ROUND_CHARS):]
        if used:
            reply = "".join(self)
            self.cut = _made_up_round_start(reply, self.nonces, len(reply) - len(window), self._fences)
            if self.cut >= 0:
                self.on_made_up_round()


class _LiveParts(_ReplyParts):
    """Emit ordinary chunks immediately; hold only confirmed tool protocol for the parser.

    A possible leaked prompt envelope (at the head of the reply, or at a line start outside a
    code fence) is held back within ``_MAX_ENVELOPE_CHARS`` until it resolves, and stripped when
    it is one (see :func:`_envelope_run`).
    """

    def __init__(self, emit: Any, field: str, content_record: list[str] | None = None,
                 nonces: tuple[str, ...] = (), on_made_up_round: Any = None):
        super().__init__(nonces, on_made_up_round)
        self.emit = emit
        self.field = field
        self.content_record = content_record
        self.pending = ""
        self.diverted = False
        self.dropped_pending = False
        self.stripped_envelope = False
        self.envelope_cut = False  # a stripped envelope did not close: the reply may be missing text
        self._emitted_chars = 0
        self._line_start = True  # the next text starts a line
        self._after_envelope = False  # the next text directly follows a stripped envelope
        self._pending_envelope = False  # ``pending`` is held as a possible envelope
        self._tick_run = 0

    def _send(self, text: str) -> None:
        """Leading content that talks about its own output rules is self-talk: reasoning, not a message."""
        if not text:
            return
        if self.field != "content":
            self.emit((self.field, text))
            return
        self._fences, self._tick_run = _fence_count(text, self._fences, self._tick_run)
        self._line_start = text.endswith("\n")
        if text.strip():
            self._after_envelope = False
        if not self.diverted and self._emitted_chars == 0 and _SELF_TALK.search(text):
            self.diverted = True
            logger.info("agy-cli: reply text talked about its own output rules; routed to reasoning: %r", text[:120])
        if self.diverted:
            self.emit(("reasoning_content", text))
        else:
            self._emitted_chars += len(text)
            if self.content_record is not None:
                self.content_record.append(text)
            self.emit(("content", text))

    @staticmethod
    def _tool_event(text: str) -> tuple[int, str]:
        """Position and state of the first confirmed or possible tool call in *text*, or (-1, 'none')."""
        for marker in _TOOL_MARK.finditer(text):
            pos = marker.start()
            state = _xml_tool_state(text, pos) if text[pos] == "<" else _bare_tool_state(text, pos)
            if state != "none":
                return pos, state
        return -1, "none"

    def _envelope_candidate(self, text: str, start: int) -> int:
        """First position >= *start* where a leaked envelope may begin, or -1."""
        if start == 0 and (self._emitted_chars == 0 or self._after_envelope
                           or (self._line_start and self._fences % 2 == 0)):
            return 0
        for match in _ENVELOPE_LINE.finditer(text, max(start - 1, 0)):
            pos = match.start() + 1
            if pos >= len(text):
                return -1
            if _fence_count(text, self._fences, self._tick_run, 0, pos)[0] % 2 == 0:
                return pos
        return -1

    def append(self, text: str) -> None:
        text = str(text or "")
        if self:
            return super().append(text)
        text = self.pending + text
        self.pending = ""
        self._pending_envelope = False
        if self.field == "content" and self._after_envelope:
            text = text.lstrip()
            if not text:
                return
        tool_pos, tool_state = self._tool_event(text)
        search = 0
        while True:
            cand = self._envelope_candidate(text, search) if self.field == "content" else -1
            if tool_pos >= 0 and (cand < 0 or tool_pos < cand):
                self._send(text[:tool_pos])
                if tool_state == "match":
                    super().append(text[tool_pos:])
                else:
                    self.pending = text[tool_pos:]
                return
            if cand < 0:
                self._send(text)
                return
            leading = self._emitted_chars == 0 and not text[:cand].strip()
            state, end, cut = _envelope_run(text, cand, leading=leading)
            if state == "match":
                self._send(text[:cand])
                self.stripped_envelope = True
                self.envelope_cut = self.envelope_cut or cut
                self._after_envelope = True
                text = text[_skip_spaces(text, end):]
                if not text:
                    return
                tool_pos, tool_state = self._tool_event(text)
                search = 0
                continue
            if state == "prefix":
                self._send(text[:cand])
                self.pending = text[cand:]
                self._pending_envelope = True
                return
            search = cand + 1

    def flush_pending(self) -> None:
        """End-of-turn ambiguity resolution: ordinary trailing markup goes out, protocol fragments do not."""
        text, self.pending = self.pending, ""
        held_envelope, self._pending_envelope = self._pending_envelope, False
        if not text:
            return
        if self.field == "content" and held_envelope:
            leading = self._emitted_chars == 0
            state, tail, _ = _envelope_run(text, 0, leading=leading)
            tail = tail if state == "prefix" else 0
            if ((leading or len(text) <= _MAX_ENVELOPE_CHARS)
                    and _is_unclosed_envelope_at_eof(text[tail:], after_envelope=self._after_envelope)):
                self.stripped_envelope = True
                self.envelope_cut = self.envelope_cut or bool(text.strip())
                return
        if self.field == "content" and self._after_envelope:
            text = text.lstrip()
            if not text:
                return
        if text.startswith("<") and _xml_tool_state(text, 0) == "prefix":
            if len(text) > 1 and not (text.startswith(_XML_OPEN) and not text[len(_XML_OPEN):].strip()):
                self.dropped_pending = True
                return
        elif _BARE_TOOL_HEAD.match(text):
            self.dropped_pending = True
            return
        self._send(text)

