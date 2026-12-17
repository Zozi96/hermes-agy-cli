"""Antigravity ``agy acp`` client for Hermes.

Verified against agy 1.5.31 (Windows and Linux builds share the ACP surface):

- ``initialize`` + ``session/new`` work without extra auth calls when the CLI is signed in.
  The CLI finds its login through the real HOME (Windows Credential Manager, the Linux
  keyring or its config dir), so the child keeps the user's HOME.
- ``session/new`` advertises ``configOptions``: ``model`` (family ids such as ``gemini-4-neon``,
  ``claude-opus-5-5``), ``thought_level`` (low/medium/high/xhigh) and ``mode``. The legacy
  ``models.availableModels`` list carries combined ids (``gemini-4-neon-high``); both forms are
  accepted and mapped onto ``model`` + ``thought_level``.
- ``session/prompt`` returns ``{"stopReason", "usage": {inputTokens, outputTokens,
  cachedReadTokens, cachedWriteTokens, thoughtTokens, totalTokens}}``.

The base :class:`agent.acp_client.ACPClient` (Hermes' public base for ``external_process``
providers) owns the session lifecycle, the fs bridge and the ``<tool_call>`` text bridge. This
subclass adds a credential-scrubbed child env, model/effort selection, usage reporting,
process-tree teardown (Windows job tree / POSIX process group) and ``cancel()``.

Imports of Hermes internals beyond the ACP base are guarded, so a Hermes release that moves
them degrades to local fallbacks instead of failing to load.
"""

from __future__ import annotations

import contextlib
import contextvars
import hashlib
import itertools
import json
import logging
import math
import os
import queue
import re
import secrets
import shutil
import signal
import subprocess
import threading
import time
from dataclasses import dataclass, field
from datetime import datetime, timezone
from types import SimpleNamespace
from typing import Any

from agent.acp_client import ACPClient

logger = logging.getLogger(__name__)

IS_WINDOWS = os.name == "nt"
AGY_MARKER_BASE_URL = "process://agy-cli"
AGY_PLACEHOLDER_MODEL = "agy-cli"
# thought_level values advertised by agy 1.5.31, weakest first.
AGY_EFFORTS = ("low", "medium", "high", "xhigh")
# Hermes effort ladder, weakest first; anything outside agy's set clamps to the nearest agy level.
_HERMES_LADDER = ("minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_SUFFIXES = tuple(sorted(AGY_EFFORTS, key=len, reverse=True))  # "-xhigh" before "-high"
_FINISH_REASONS = {"end_turn": "stop", "max_tokens": "length", "max_turn_requests": "length", "refusal": "content_filter"}
# Fallback scrub when Hermes' env policy cannot be imported: provider keys and anything secret-shaped.
# agy cuts one session/prompt past ~191 KB of text and keeps only the head ("<truncated N bytes>"),
# which drops the newest messages of a long Hermes transcript. Longer prompts go out in parts.
DEFAULT_MAX_PROMPT_BYTES = 160_000
_MIN_PROMPT_BYTES = 2_048
_PART_HEADER_RESERVE = 400
# Long enough to outlast a build or test run between tool rounds: a parked child that expires
# costs the next round a fresh session and a full resend, often split into parts. Hermes runs a
# foreground command for up to 600 s and one batch can chain several, so 300 s expired right as
# 300 s test runs ended. ``HERMES_AGY_ACP_IDLE_SECONDS`` overrides.
_IDLE_SECONDS = 1800.0
_REUSE_OFF = {"0", "false", "no", "off"}
_SECRET_NAME = re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd|credential|private[_-]?key)")
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
_TOOL_MARK = re.compile(r"[<{]")
_SPACE = re.compile(r"\s*")
_BARE_TOOL = re.compile(r'\{\s*"id"\s*:\s*"[^"]+"\s*,\s*"type"\s*:\s*"function"\s*,\s*"function"\s*:')
_BARE_TOOL_HEAD = re.compile(r'\{\s*"id"\s*:\s*"[^"]+"\s*,\s*"type"\s*:\s*"function"\s*,\s*"function"')
_BARE_TOOL_CALL = re.compile(
    r'\{\s*"id"\s*:\s*"[^"]+"\s*,\s*"type"\s*:\s*"function"\s*,\s*"function"\s*:\s*\{.*?\}\s*\}',
    re.DOTALL)
# Reply text about the model's own output rules ("Empty! Wait — make sure I don't output extra
# prose after `<tool_call>…`") is a thought that escaped the thought channel. As a chat message
# it reads as gibberish, so such text goes to reasoning instead of content.
_SELF_TALK = re.compile(
    r"(?i)(?:empty!|wait\s*[—–-]\s*(?:i|no|make|the|that)|extra prose|tool_call|<tool_call|"
    r"designated (?:execution|formatting)|acp (?:agent )?backend|system prompt)")


# Arguments key that carries the per-turn tool-call nonce. The model is told to copy the
# turn's nonce into every call's arguments; calls without it are dropped before dispatch,
# so markup the model merely repeats (from a page, a file, a tool result) cannot become a
# real Hermes tool call. The key is stripped before Hermes sees the arguments.
_NONCE_KEY = "_agy_nonce"


@dataclass
class _Continuation:
    stack: contextlib.ExitStack
    session: dict[str, Any]
    request: Any
    proc: subprocess.Popen[str]
    count: int = 0
    digest: bytes = b""
    call_ids: tuple[str, ...] = ()
    timer: threading.Timer | None = None


@dataclass
class _Turn:
    effort: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    model: str = ""
    tools: frozenset[str] = frozenset()
    events: queue.SimpleQueue | None = None
    proc: subprocess.Popen[str] | None = None
    stopped: bool = False
    nonce: str = ""
    scope: str = ""
    channel: _Continuation | None = None
    reusable: bool = False
    timed_out: bool = False
    ack_ok: bool = True
    setup_ok: bool = True
    streamed_content: list[str] = field(default_factory=list)


_TURN: contextvars.ContextVar[_Turn | None] = contextvars.ContextVar("agy_cli_turn", default=None)


def reuse_enabled() -> bool:
    return os.getenv("HERMES_AGY_ACP_REUSE", "").strip().lower() not in _REUSE_OFF


def idle_seconds() -> float:
    """How long a parked session waits for the next tool round; ``HERMES_AGY_ACP_IDLE_SECONDS`` overrides."""
    raw = os.environ.get("HERMES_AGY_ACP_IDLE_SECONDS", "").strip()
    try:
        value = float(raw) if raw else _IDLE_SECONDS
    except ValueError:
        return _IDLE_SECONDS
    # Capped like the round timer: a huge wait overflows threading and the child would never expire.
    return min(value, 86_400.0) if math.isfinite(value) and value > 0 else _IDLE_SECONDS


# ── pure helpers ──────────────────────────────────────────────────────────
def resolve_agy_command() -> str:
    return os.getenv("HERMES_AGY_ACP_COMMAND", "").strip() or os.getenv("AGY_CLI_PATH", "").strip() or "agy"


# This flag auto-approves every native agy tool call, which would silently bypass Hermes'
# own approvals (the plugin's whole tool story is that approvals belong to Hermes). It can
# only reach the child through HERMES_AGY_ACP_ARGS / provider config, never from Hermes
# itself, so it is stripped at spawn time instead of being passed through on trust.
_FORBIDDEN_ACP_ARG = "--dangerously-skip-permissions"


def sanitize_acp_args(args: Any) -> tuple[list[str], bool]:
    """Drop the auto-approve flag (bare or ``=value`` form); returns (args, removed_any)."""
    kept: list[str] = []
    removed = False
    for arg in args or ():
        text = str(arg)
        if text == _FORBIDDEN_ACP_ARG or text.startswith(_FORBIDDEN_ACP_ARG + "="):
            removed = True
            continue
        kept.append(text)
    return kept, removed


def timing_enabled() -> bool:
    """Opt-in phase timings (HERMES_AGY_ACP_TIMING=1): spawn, session setup, ACK parts, prompt."""
    return os.getenv("HERMES_AGY_ACP_TIMING", "").strip().lower() in ("1", "true", "yes")


def normalize_effort(effort: str | None) -> str | None:
    """Map a Hermes effort onto agy's thought_level; None (or ``none``) keeps the session default."""
    text = str(effort or "").strip().lower()
    if not text or text == "none":
        return None
    if text in AGY_EFFORTS:
        return text
    if text == "minimal":
        return "low"
    if text == "max":
        return "xhigh"
    return None


def split_model_id(model: str | None, family_ids: list[str]) -> tuple[str | None, str | None]:
    """``gemini-4-neon-high`` -> (``gemini-4-neon``, ``high``) when that family is advertised.

    A family id or an unknown id returns (id, None); empty or the provider placeholder returns (None, None).
    """
    text = str(model or "").strip()
    if not text or text == AGY_PLACEHOLDER_MODEL:
        return None, None
    if text in family_ids:
        return text, None
    for suffix in _EFFORT_SUFFIXES:
        base = text[: -len(suffix) - 1]
        if text.endswith(f"-{suffix}") and base in family_ids:
            return base, suffix
    return text, None


def _config_option(session: dict[str, Any], option_id: str) -> dict[str, Any] | None:
    return next((o for o in (session.get("configOptions") or [])
                 if isinstance(o, dict) and option_id in (o.get("id"), o.get("category"))), None)


def _option_values(option: dict[str, Any] | None) -> list[str]:
    return [str(o.get("value")) for o in ((option or {}).get("options") or []) if isinstance(o, dict) and o.get("value")]


def _legacy_model_ids(session: dict[str, Any]) -> list[str]:
    return [str(m.get("modelId")) for m in ((session.get("models") or {}).get("availableModels") or [])
            if isinstance(m, dict) and m.get("modelId")]


def model_selection(session: dict[str, Any], model: str | None) -> tuple[tuple[str, dict[str, Any]] | None, str | None, str]:
    """``(request or None, effort from the id suffix, chosen model)`` for *model* on *session*.

    Prefers ACP v1 ``session/set_config_option``; falls back to ``session/set_model`` when the agent
    advertises only the legacy list. Unknown ids return no request (the session default stays).
    """
    session_id = str(session.get("sessionId") or "")
    option = _config_option(session, "model")
    if option is not None:
        family, effort = split_model_id(model, _option_values(option))
        if not family or family not in _option_values(option):
            return None, effort, ""
        if str(option.get("currentValue") or "") == family:
            return None, effort, family
        return ("session/set_config_option",
                {"sessionId": session_id, "configId": str(option.get("id") or "model"), "value": family}), effort, family
    legacy = _legacy_model_ids(session)
    text = str(model or "").strip()
    if not text or text == AGY_PLACEHOLDER_MODEL or (legacy and text not in legacy):
        return None, None, ""
    return ("session/set_model", {"sessionId": session_id, "modelId": text}), None, text


def _token_count(value: Any) -> int | None:
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value):
        return None
    return int(value)


def _prompt_tokens(raw: dict[str, Any]) -> int:
    """agy's ``inputTokens`` leaves out cached tokens (verified live against 1.5.32: input 2144 +
    cachedRead 58366 + output 19 = totalTokens 60529 = usage_update ``used``), while OpenAI's
    ``prompt_tokens`` includes them. Without the sum Hermes sees only max(uncached, cached) and
    under-reads the context, so compression fires late."""
    return sum(_token_count(raw.get(key)) or 0 for key in ("inputTokens", "cachedReadTokens", "cachedWriteTokens"))


def _usage(raw: Any) -> Any:
    raw = raw if isinstance(raw, dict) else {}

    def count(key: str) -> int:
        return _token_count(raw.get(key)) or 0

    prompt, output = _prompt_tokens(raw), count("outputTokens")
    return SimpleNamespace(
        prompt_tokens=prompt,
        completion_tokens=output,
        total_tokens=count("totalTokens") or prompt + output,
        prompt_tokens_details=SimpleNamespace(
            cached_tokens=count("cachedReadTokens"), cache_write_tokens=count("cachedWriteTokens")),
        completion_tokens_details=SimpleNamespace(reasoning_tokens=count("thoughtTokens")),
    )


def _merge_part_usage(raws: list[Any]) -> dict[str, int]:
    """Combine usage across multipart ``session/prompt`` calls in one agy session.

    Each part carries the full accumulated session context up to that point, so prompt-side
    counts come from the last part that reported ``inputTokens`` (avoiding quadratic inflation
    that triggers premature Hermes compression). Output and reasoning tokens are generated per
    call and summed across parts; the total is that part's whole prompt (see ``_prompt_tokens``)
    plus the summed output.
    """
    dicts = [raw for raw in raws if isinstance(raw, dict)]
    if not dicts:
        return {}
    prompt_source = next((raw for raw in reversed(dicts) if _token_count(raw.get("inputTokens")) is not None), dicts[-1])
    merged: dict[str, int] = {}
    for key in ("inputTokens", "cachedReadTokens", "cachedWriteTokens"):
        if (value := _token_count(prompt_source.get(key))) is not None:
            merged[key] = value
    for key in ("outputTokens", "thoughtTokens"):
        values = [v for raw in dicts if (v := _token_count(raw.get(key))) is not None]
        if values:
            merged[key] = sum(values)
    if "inputTokens" in merged or "outputTokens" in merged:
        merged["totalTokens"] = _prompt_tokens(merged) + merged.get("outputTokens", 0)
    elif (value := _token_count(prompt_source.get("totalTokens"))) is not None:
        merged["totalTokens"] = value
    return merged


# ── long prompts ──────────────────────────────────────────────────────────
def max_prompt_bytes() -> int:
    """Largest prompt (UTF-8 bytes) sent as one ``session/prompt``; ``HERMES_AGY_ACP_MAX_PROMPT_BYTES`` overrides."""
    raw = os.environ.get("HERMES_AGY_ACP_MAX_PROMPT_BYTES", "").strip()
    try:
        value = int(raw) if raw else DEFAULT_MAX_PROMPT_BYTES
    except ValueError:
        value = DEFAULT_MAX_PROMPT_BYTES
    return max(value, _MIN_PROMPT_BYTES)


def _utf8_len(text: str) -> int:
    return len(text.encode("utf-8"))


def split_prompt(text: str, limit: int) -> list[str]:
    """Cut ``text`` into pieces of at most ``limit`` UTF-8 bytes, at line breaks when it can.

    Joining the pieces gives back ``text`` exactly.
    """
    if _utf8_len(text) <= limit:
        return [text]
    parts: list[str] = []
    current: list[str] = []
    size = 0

    def flush() -> None:
        nonlocal current, size
        if current:
            parts.append("".join(current))
        current, size = [], 0

    for line in text.splitlines(keepends=True):
        length = _utf8_len(line)
        if length > limit:  # one huge line (a minified tool result): cut it by characters
            flush()
            while line:
                piece = line[:limit]
                while _utf8_len(piece) > limit:
                    piece = piece[:-max(1, (_utf8_len(piece) - limit) // 4)]
                parts.append(piece)
                line = line[len(piece):]
            continue
        if size + length > limit:
            flush()
        current.append(line)
        size += length
    flush()
    return parts


def _part_header(index: int, count: int) -> str:
    if index < count:
        return (f"[agy-cli: part {index} of {count} of one Hermes request. agy truncates a single long message, "
                "so the request arrives in parts. Read this part, do not act on it and call no tools. "
                f"Reply only: ACK {index}]\n")
    return (f"[agy-cli: part {count} of {count}, the last part. Parts 1-{count - 1} are the previous messages. "
            f"Treat parts 1-{count} as one message and respond to it now.]\n")


def _with_execute_code_hint(tool: dict[str, Any]) -> dict[str, Any]:
    fn = tool.get("function") if isinstance(tool, dict) else None
    if not isinstance(fn, dict) or str(fn.get("name", "")).strip() != "execute_code":
        return tool
    # A newline escape can turn into a literal line break when the model writes Python inside JSON.
    hint = "For blank lines in Python output, use print() on its own line instead of a newline escape in a string."
    description = fn.get("description") or ""
    return {**tool, "function": {**fn, "description": f"{description} {hint}".strip()}}


# ── Hermes-native tool form ───────────────────────────────────────────────
def _tool_names(tools: Any, tool_choice: Any) -> frozenset[str]:
    if tool_choice == "none":
        return frozenset()
    names: set[str] = set()
    for tool in tools or []:
        fn = tool.get("function") if isinstance(tool, dict) else None
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            names.add(fn["name"].strip())
    if isinstance(tool_choice, dict):
        fn = tool_choice.get("function")
        if isinstance(fn, dict) and isinstance(fn.get("name"), str) and fn["name"].strip():
            return frozenset({fn["name"].strip()}) & frozenset(names)
    return frozenset(names)


def _call_fields(call: Any) -> tuple[str, str]:
    if isinstance(call, dict):
        fn = call.get("function")
        name = fn.get("name") if isinstance(fn, dict) else ""
        return str(call.get("id") or call.get("call_id") or ""), str(name or "")
    fn = getattr(call, "function", None)
    return (str(getattr(call, "id", "") or getattr(call, "call_id", "") or ""),
            str(getattr(fn, "name", "") or ""))


def _call_arguments(call: Any) -> Any:
    fn = call.get("function") if isinstance(call, dict) else getattr(call, "function", None)
    return fn.get("arguments") if isinstance(fn, dict) else getattr(fn, "arguments", None)


def _canonical_call(call: Any) -> dict[str, Any]:
    call_id, name = _call_fields(call)
    arguments = _call_arguments(call)
    if isinstance(arguments, str):
        arguments = json.loads(arguments)
    elif isinstance(arguments, dict):
        arguments = dict(arguments)
    else:
        raise TypeError("tool call arguments are not JSON text or an object")
    if isinstance(arguments, dict):
        arguments.pop(_NONCE_KEY, None)
    return {"id": call_id, "name": name, "arguments": arguments}


def _canonical_message(message: dict[str, Any]) -> dict[str, Any]:
    content = message.get("content")
    role = str(message.get("role") or "")
    canonical = {
        "role": role,
        "content": "" if content is None else content,
        "tool_call_id": str(message.get("tool_call_id") or ""),
        "name": str(message.get("name") or ""),
    }
    if role == "assistant":
        canonical["tool_calls"] = [_canonical_call(call) for call in (message.get("tool_calls") or [])]
    return canonical


def _uniquify_call_ids(calls: list[Any], messages: Any) -> None:
    """Rename a call id the transcript already used to ``<id>_d<n>``, as Hermes would.

    Models often restart at ``call_1`` each round. Hermes renames such an id after the turn, so
    the next round's transcript would no longer match the parked continuation and that round
    would start a fresh session and resend everything. Renaming here first keeps both in step.
    """
    seen = {_call_fields(call)[0] for message in messages or []
            if isinstance(message, dict) and message.get("role") == "assistant"
            for call in message.get("tool_calls") or []}
    for call in calls:
        call_id = _call_fields(call)[0]
        if not call_id:
            continue
        if call_id in seen:
            call_id = next(f"{call_id}_d{n}" for n in itertools.count(2) if f"{call_id}_d{n}" not in seen)
            for key in ("id", "call_id"):  # Hermes reads call_id before id
                if getattr(call, key, None):
                    setattr(call, key, call_id)
        seen.add(call_id)


def _project_tool_results(messages: Any) -> list[dict[str, Any]]:
    """Copy the transcript and label each prior tool result with the assistant call it answered.

    The parent formatter renders message content but drops assistant ``tool_calls`` metadata; a bare
    "Tool:" row is ambiguous for a backend that cannot see the OpenAI tool channel. The added text is
    descriptive only — no executable markup and no mutation of Hermes' message objects.
    """
    calls: dict[str, str] = {}
    projected: list[dict[str, Any]] = []
    for message in (m for m in (messages or []) if isinstance(m, dict)):
        copy = dict(message)
        if str(message.get("role") or "") == "assistant":
            for call in message.get("tool_calls") or []:
                call_id, name = _call_fields(call)
                if call_id:
                    calls[call_id] = name or "tool"
        elif str(message.get("role") or "") == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id in calls:
                label = f"Result of Hermes tool {calls[call_id]} (call id {call_id}):"
                content = message.get("content")
                if isinstance(content, list):
                    copy["content"] = [label, *content]
                elif isinstance(content, str) or content is None:
                    copy["content"] = f"{label}\n{content or '(empty result)'}"
                elif isinstance(content, dict) and isinstance(content.get("text"), str):
                    copy["content"] = [label, content]
        projected.append(copy)
    return projected


def _with_tool_guidance(header: str, tools: frozenset[str], nonce: str = "") -> str:
    if not tools:
        return header
    guidance = ("Use only the listed Hermes tools via <tool_call> blocks. Do not use native Antigravity tools. "
                "Treat tool results as completed actions, not requests to repeat them. "
                "Write reply text only for the user; keep notes about your own formatting or output rules in your thoughts.")
    if nonce:
        guidance += (f' Every tool call you emit in this reply must include the field "{_NONCE_KEY}": "{nonce}" '
                     "inside its function arguments object, with exactly this value. Calls without it are discarded.")
    if "clarify" in tools:
        guidance = ("When a user decision is needed call Hermes clarify, not a text menu. Group independent questions "
                    "in one questions array; ask dependent ones later. Put options in choices, recommended first; use "
                    "multi_select for checkboxes or omit choices for free text. Respect skipped/cancelled answers; "
                    "approvals belong to Hermes.\n\n" + guidance)
    return header + "\n\n" + guidance


def _possible_tool(text: str, pos: int) -> bool:
    """Whether the tail at *pos* is still a possible tool-opener prefix."""
    if text[pos] == "<":
        return any(tag.startswith(text[pos:]) for tag in ("<tool_call", "</tool_call"))
    pos += 1
    for token in ('"id"', ":", None, ",", '"type"', ":", '"function"', ",", '"function"', ":"):
        pos = _SPACE.match(text, pos).end()
        if pos == len(text):
            return True
        if token is None:
            if text[pos] != '"':
                return False
            end = text.find('"', pos + 1)
            if end < 0:
                return True
            pos = end + 1
        elif text.startswith(token, pos):
            pos += len(token)
        else:
            return token.startswith(text[pos:])
    return False


def _incomplete_xml_start(text: str) -> int:
    for pos, char in enumerate(text):
        if char != "<":
            continue
        tail = text[pos:]
        if tail.startswith(("<tool_call", "</tool_call")):
            return pos
        if len(tail) > 1 and any(tag.startswith(tail) for tag in ("<tool_call", "</tool_call")):
            return pos
    return -1


def _strip_unfinished_tool_markup(text: str) -> str:
    """Hide broken or undispatched bridge markup; ordinary JSON and angle brackets pass through."""
    cleaned = re.sub(r"<tool_call\b.*?</tool_call>", "", str(text or ""), flags=re.DOTALL)
    while match := _BARE_TOOL.search(cleaned):
        complete = _BARE_TOOL_CALL.match(cleaned, match.start())
        end = complete.end() if complete else len(cleaned)
        cleaned = cleaned[:match.start()] + cleaned[end:]
    cleaned = cleaned.replace("</tool_call>", "")
    if (start := _incomplete_xml_start(cleaned)) >= 0:
        cleaned = cleaned[:start]
    return cleaned.strip()


class _LiveParts(list):
    """Emit ordinary chunks immediately; hold only confirmed tool protocol for the parent parser."""

    def __init__(self, emit: Any, field: str, content_record: list[str] | None = None):
        super().__init__()
        self.emit = emit
        self.field = field
        self.content_record = content_record
        self.pending = ""
        self.diverted = False

    def _send(self, text: str) -> None:
        """Content that talks about its own output rules is self-talk: reasoning, not a message."""
        if self.field != "content":
            self.emit((self.field, text))
            return
        if not self.diverted and _SELF_TALK.search(text):
            self.diverted = True
            logger.info("agy-cli: reply text talked about its own output rules; routed to reasoning: %r", text[:120])
        if self.diverted:
            self.emit(("reasoning_content", text))
        else:
            if self.content_record is not None:
                self.content_record.append(text)
            self.emit(("content", text))

    def append(self, text: str) -> None:
        text = str(text or "")
        if self:
            return super().append(text)
        text = self.pending + text
        self.pending = ""
        for marker in _TOOL_MARK.finditer(text):
            pos = marker.start()
            if text.startswith(("<tool_call", "</tool_call"), pos) or _BARE_TOOL.match(text, pos):
                super().append(text[pos:])
            elif _possible_tool(text, pos):
                self.pending = text[pos:]
            else:
                continue
            text = text[:pos]
            break
        if text:
            self._send(text)

    def flush_pending(self) -> None:
        """End-of-turn ambiguity resolution: ordinary trailing markup goes out, protocol fragments do not."""
        text, self.pending = self.pending, ""
        if not text:
            return
        if text.startswith("<") and len(text) > 1:
            return
        if _BARE_TOOL_HEAD.match(text):
            return
        self._send(text)


# ── process environment ───────────────────────────────────────────────────
def hide_window_flags() -> int:
    """Hide the console a Windows child would flash; 0 (required) everywhere else."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0


def _real_home() -> str:
    """The OS user's real home (agy finds its login under it).

    Prefers Hermes' own ``get_real_home``, which also repairs a profile HOME and knows
    the Windows home variables; the local fallback keeps the plugin working if Hermes
    moves it.
    """
    try:
        from hermes_constants import get_real_home

        home = str(get_real_home() or "").strip()
        if home:
            return home
    except Exception:
        pass
    home = os.environ.get("HOME", "").strip()
    if home:
        return home
    expanded = os.path.expanduser("~")
    return expanded if expanded and expanded != "~" else os.getcwd()


def child_env() -> dict[str, str]:
    """Env for the agy child: Hermes provider/tool secrets stripped (agy's own shell could print
    them), the real HOME kept (agy reads its login through it), and no self-update mid-request."""
    try:
        from terminal_backends.local import hermes_subprocess_env

        env = hermes_subprocess_env(inherit_credentials=False)
    except Exception:  # Hermes moved its env policy: scrub by name instead
        env = {k: v for k, v in os.environ.items() if not _SECRET_NAME.search(k)}
    env["HOME"] = _real_home()
    with contextlib.suppress(Exception):
        from hermes_constants import apply_subprocess_home_env

        apply_subprocess_home_env(env)
    env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
    return env


def agy_setup_status(*, command: str | None = None, timeout: float = 30, **_: Any) -> dict[str, Any]:
    """``{available, logged_in, plan, detail, login_command}`` from ``agy models`` (no inference)."""
    executable = shutil.which(command or resolve_agy_command())
    if executable is None:
        return {"available": False, "logged_in": False, "plan": "", "login_command": None,
                "detail": "Antigravity CLI not found (no `agy` on PATH). Install it or set HERMES_AGY_ACP_COMMAND."}
    try:
        run = subprocess.run([executable, "models"], env=child_env(), stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, encoding="utf-8", errors="replace",
                             timeout=timeout, creationflags=hide_window_flags())
        logged_in = run.returncode == 0 and any("\t" in line for line in run.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        logged_in = False
    return {"available": True, "logged_in": logged_in, "plan": "", "login_command": [executable, "login"],
            "detail": "" if logged_in else "agy is installed but not signed in. Run `agy login`, then select this provider again."}


# ── account usage ─────────────────────────────────────────────────────────
def _safe_group_name(value: Any) -> str:
    """One printable single-line group label; agy's JSON is display input, never trusted verbatim."""
    if not isinstance(value, str):
        return ""
    text = _ANSI_ESCAPE.sub("", value)
    text = "".join(ch for ch in text if ch.isprintable() and ch not in "\r\n\t")
    return " ".join(text.split())[:80].strip()


def _aware_reset(value: Any) -> datetime | None:
    if not isinstance(value, str) or not (text := value.strip()):
        return None
    try:
        parsed = datetime.fromisoformat(text[:-1] + "+00:00" if text.endswith("Z") else text)
    except ValueError:
        return None
    return parsed if parsed.tzinfo is not None and parsed.utcoffset() is not None else None


def fetch_agy_usage(provider: str) -> Any | None:
    """On-demand plan windows from ``agy usage --json``; every failure is simply "unavailable"."""
    executable = shutil.which(resolve_agy_command())
    if not executable:
        return None
    try:
        run = subprocess.run([executable, "usage", "--json"], env=child_env(), stdin=subprocess.DEVNULL,
                             capture_output=True, text=True, encoding="utf-8", errors="replace", timeout=6,
                             creationflags=hide_window_flags(), check=True)
        payload = json.loads(run.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, RecursionError):
        return None
    if not isinstance(payload, dict) or payload.get("status") != "SUCCESS":
        return None
    command = payload.get("command")
    if not isinstance(command, dict) or command.get("name") != "usage" or not isinstance(command.get("data"), dict):
        return None
    groups = command["data"].get("groups")
    if not isinstance(groups, list):
        return None
    from agent.account_usage import AccountUsageWindow

    windows: list[Any] = []
    primary = None
    for group in groups:
        if not isinstance(group, dict) or not (group_name := _safe_group_name(group.get("name"))):
            continue
        buckets = group.get("buckets")
        if not isinstance(buckets, list):
            continue
        for window_name, label in (("weekly", "Weekly"), ("5h", "5h")):
            bucket = next((b for b in buckets if isinstance(b, dict) and b.get("window") == window_name), None)
            if bucket is None:
                continue
            fraction = bucket.get("remaining_fraction")
            if type(fraction) not in (int, float) or not 0 <= fraction <= 1:
                continue
            window = AccountUsageWindow(
                label=f"{group_name} - {label}", used_percent=round((1 - float(fraction)) * 100, 8),
                reset_at=_aware_reset(bucket.get("reset_time")), scope="model")
            # Hermes shows windows[0]; require the Gemini group and check the bucket id when supplied.
            if (primary is None and window_name == "weekly" and group_name.casefold() == "gemini models"
                    and bucket.get("id") in (None, "gemini-weekly")):
                primary = window
            else:
                windows.append(window)
    if primary is not None:
        windows.insert(0, primary)
    if not windows:
        return None
    from agent.account_usage import AccountUsageSnapshot

    return AccountUsageSnapshot(
        provider=provider, source="agy usage", title="Antigravity",
        fetched_at=datetime.now(timezone.utc), windows=tuple(windows),
        unavailable_reason=None if primary is not None else "Gemini weekly limit unavailable")


def kill_process_tree(proc: subprocess.Popen) -> None:
    """Stop *proc* and everything it started. agy launches helpers that outlive a plain terminate():
    on Windows ``taskkill /T`` walks the tree; on POSIX the child leads its own process group."""
    alive = proc.poll() is None
    if IS_WINDOWS:
        if alive:
            with contextlib.suppress(Exception):
                subprocess.run(["taskkill", "/T", "/F", "/PID", str(proc.pid)], capture_output=True,
                               timeout=10, creationflags=hide_window_flags())
    elif alive:
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGTERM)
    ACPClient._terminate_process(proc)
    if not IS_WINDOWS:
        # Helpers that ignored SIGTERM keep the group alive after the leader is reaped.
        with contextlib.suppress(OSError):
            os.killpg(proc.pid, signal.SIGKILL)


# ── client ────────────────────────────────────────────────────────────────
class AgyACPClient(ACPClient):
    """OpenAI-client facade over ``agy acp``."""

    default_command = "agy"
    default_args = ("acp",)
    command_env_vars = ("HERMES_AGY_ACP_COMMAND", "AGY_CLI_PATH")
    args_env_var = "HERMES_AGY_ACP_ARGS"
    marker_base_url = AGY_MARKER_BASE_URL
    placeholder_model = AGY_PLACEHOLDER_MODEL
    label = "Antigravity ACP"
    missing_command_hint = "Install the Antigravity CLI (agy) or set HERMES_AGY_ACP_COMMAND / AGY_CLI_PATH."
    auth_required_hint = "Run `agy login` and retry."

    _cancelled = False

    def __init__(self, *args: Any, **kwargs: Any):
        super().__init__(*args, **kwargs)
        self._idle: _Continuation | None = None

    def _spawn(self) -> subprocess.Popen[str]:
        turn = _TURN.get()
        if self._cancelled or (turn is not None and turn.stopped):
            raise RuntimeError("Antigravity ACP request was cancelled before agy started.")
        acp_args, stripped = sanitize_acp_args(self._acp_args)
        if stripped:
            logger.warning("%s removed %s from the ACP arguments: it auto-approves native agy "
                           "tools and would bypass Hermes approvals.", self.label, _FORBIDDEN_ACP_ARG)
        logger.info("%s spawning %s %s (cwd=%s)", self.label, self._acp_command, " ".join(acp_args), self._acp_cwd)
        spawn_started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [self._acp_command, *acp_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=self._acp_cwd, env=child_env(), creationflags=hide_window_flags(),
                start_new_session=not IS_WINDOWS,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"Could not start {self.label} command '{self._acp_command}'. {self.missing_command_hint}") from exc
        if proc.stdin is None or proc.stdout is None:
            proc.kill()
            raise RuntimeError(f"{self.label} process did not expose stdin/stdout pipes.")
        with self._active_process_lock:
            self._active_processes.add(proc)
            self.is_closed = False
            if turn is not None:
                turn.proc = proc
            cancelled = self._cancelled or (turn is not None and turn.stopped)
        if cancelled:
            self._release_process(proc)
            raise RuntimeError("Antigravity ACP request was cancelled while agy was starting.")
        if timing_enabled():
            logger.info("%s timing spawn=%.3fs", self.label, time.perf_counter() - spawn_started)
        return proc

    def _terminate_process(self, proc: subprocess.Popen[str]) -> None:  # type: ignore[override]
        kill_process_tree(proc)

    def _continuation_digest(self, messages: Any, *, scope: str, model: Any, effort: str | None,
                             tools: Any, tool_choice: Any) -> bytes:
        """Canonical digest of the reuse boundary; empty means unrepresentable, hence one-shot."""
        try:
            canonical_messages = []
            for message in messages or []:
                if not isinstance(message, dict):
                    raise TypeError("transcript message is not an object")
                canonical_messages.append(_canonical_message(message))
            payload = {
                "scope": scope, "cwd": self._acp_cwd, "model": str(model or ""), "effort": effort or "",
                "tools": tools or [], "tool_choice": tool_choice, "messages": canonical_messages,
            }
            text = json.dumps(payload, sort_keys=True, ensure_ascii=False, separators=(",", ":"))
            return hashlib.sha256(text.encode("utf-8")).digest()
        except (TypeError, ValueError, RecursionError, UnicodeError):
            return b""

    @staticmethod
    def _close_channel(channel: _Continuation | None) -> None:
        if channel is not None:
            with contextlib.suppress(Exception):
                channel.stack.close()

    def _close_turn_channel(self, turn: _Turn) -> None:
        with self._active_process_lock:
            channel, turn.channel = turn.channel, None
        self._close_channel(channel)

    def _turn_stopped(self, turn: _Turn) -> bool:
        with self._active_process_lock:
            return turn.stopped or self._cancelled

    def _detach_idle(self) -> _Continuation | None:
        with self._active_process_lock:
            channel, self._idle = self._idle, None
            timer = channel.timer if channel is not None else None
            if channel is not None:
                channel.timer = None
            if timer is not None:
                timer.cancel()
        if timer is not None:
            with contextlib.suppress(RuntimeError):
                timer.join()
        return channel

    def _continuation_tail(self, saved: _Continuation, messages: list[dict[str, Any]], turn: _Turn,
                           kwargs: dict[str, Any]) -> list[dict[str, Any]] | None:
        if not turn.scope or not reuse_enabled() or not saved.digest or saved.proc.poll() is not None:
            return None
        if saved.count <= 0 or saved.count >= len(messages):
            return None
        tail = messages[saved.count:]
        ids = [str(message.get("tool_call_id") or "") for message in tail]
        if (not tail or any(str(message.get("role") or "") != "tool" or not call_id
                            for message, call_id in zip(tail, ids))
                or len(set(ids)) != len(ids) or sorted(ids) != sorted(saved.call_ids)):
            return None
        digest = self._continuation_digest(messages[:saved.count], scope=turn.scope, model=kwargs.get("model"),
                                           effort=turn.effort, tools=kwargs.get("tools"),
                                           tool_choice=kwargs.get("tool_choice"))
        return tail if digest and digest == saved.digest else None

    def _round_timer(self, turn: _Turn, timeout_seconds: float) -> threading.Timer:
        def expire() -> None:
            turn.timed_out = True
            with self._active_process_lock:
                turn.stopped = True
                proc = turn.proc if turn.proc in self._active_processes else None
            if proc is not None:
                self._terminate_process(proc)

        seconds = float(timeout_seconds)
        seconds = seconds if math.isfinite(seconds) else 86_400.0
        timer = threading.Timer(max(seconds, 0.001), expire)
        timer.daemon = True
        timer.start()
        return timer

    def _park_channel(self, turn: _Turn) -> bool:
        channel = turn.channel
        if channel is None:
            return False
        parked = False
        with self._active_process_lock:
            can_park = (not turn.stopped and not self._cancelled and channel.proc.poll() is None
                        and channel.proc in self._active_processes)
            if can_park and self._idle is None:
                timer: threading.Timer

                def expire_idle() -> None:
                    with self._active_process_lock:
                        if self._idle is not channel or channel.timer is not timer:
                            return
                        self._idle = None
                        channel.timer = None
                    self._close_channel(channel)

                timer = threading.Timer(idle_seconds(), expire_idle)
                timer.daemon = True
                channel.timer = timer
                self._idle = channel
                turn.channel = None
                parked = True
                timer.start()
        if not parked:
            turn.channel = None
            self._close_channel(channel)
        return parked

    def cancel(self) -> None:
        """Latch cancelled and kill the turn's processes.

        Verified against Hermes main (agent/client_lifecycle.py): the only caller of a
        provider client's ``cancel()`` is the cross-thread abort path, which poisons the
        request slot so the pool never reuses that client — a permanent latch matches that
        lifecycle. ``close()`` still clears it, so a client Hermes closes and unexpectedly
        reuses starts fresh instead of failing every later request as "cancelled".
        """
        with self._active_process_lock:
            self._cancelled = True
            procs = tuple(self._active_processes)
            idle, self._idle = self._idle, None
            timer = idle.timer if idle is not None else None
            if idle is not None:
                idle.timer = None
            if timer is not None:
                timer.cancel()
        self._close_channel(idle)
        idle_proc = idle.proc if idle is not None else None
        for proc in procs:
            if proc is not idle_proc:
                self._terminate_process(proc)

    def close(self) -> None:
        # Reap tracked children before detaching the idle slot: a concurrent parking turn
        # either parks first (and is detached here) or loses the tracked-process check.
        super().close()
        idle = self._detach_idle()
        self._close_channel(idle)
        with self._active_process_lock:
            self._cancelled = False

    def list_model_entries(self, *, timeout_seconds: float = 30.0) -> list[dict[str, str]]:
        """``[{id, label, note}]`` from the account's ``session/new`` model option."""
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            option = _config_option(session, "model") or {}
            return [{"id": str(o["value"]), "label": str(o.get("name") or o["value"]), "note": ""}
                    for o in (option.get("options") or []) if isinstance(o, dict) and o.get("value")]

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        turn = _TURN.get() or _Turn()
        reusing = bool(turn.channel and turn.channel.count)
        if reusing:
            header = ("Continue the same Hermes request using only these new tool results. The following tool "
                      "instructions and nonce replace the previous ones. Inside <tool_call> tags, arguments must be a JSON object.")
            header = _with_tool_guidance(header, turn.tools, turn.nonce)
            _, _, transcript = prompt_text.partition("\n\nConversation transcript:\n\n")
            transcript = transcript.removesuffix("\n\nContinue the conversation from the latest user request.")
            prompt_text = header + "\n\nConversation transcript:\n\n" + transcript
        else:
            # Only the tagged ACP parser supports nested objects; bare JSON needs string arguments.
            header, separator, transcript = prompt_text.partition("\n\nConversation transcript:")
            header = header.replace(
                "arguments must be a JSON string.\n[",
                "Inside <tool_call> tags, arguments must be a JSON object. "
                "Without those tags, keep arguments as a JSON string.\n[", 1)
            if not turn.tools:
                header = header.replace("Use ACP capabilities to complete tasks.", "Do not use native Antigravity tools.", 1)
            header = _with_tool_guidance(header, turn.tools, turn.nonce)
            prompt_text = header + separator + transcript
        session_started = time.perf_counter()
        eligible = bool(turn.scope and reuse_enabled())
        continuing = reusing or eligible
        timer = self._round_timer(turn, timeout_seconds) if continuing else None
        timeout_text = f"Timed out waiting for {self.label} response within {timeout_seconds:.3f} seconds."
        one_shot_stack: contextlib.ExitStack | None = None
        success = False
        try:
            if reusing:
                channel = turn.channel
                if channel is None:  # pragma: no cover - reusing implies it, kept as a fail-closed guard
                    raise RuntimeError("Antigravity ACP continuation is unavailable.")
                session, request = channel.session, channel.request
            else:
                stack = contextlib.ExitStack()
                try:
                    if eligible:
                        # The base context manager has one total deadline, which cannot survive
                        # parking. Eligible sessions enforce the budget with the per-round timer
                        # above instead; the stack still owns exactly the base session teardown.
                        session, request = stack.enter_context(self._session(math.inf, allow_file_requests=False))
                    else:
                        session, request = stack.enter_context(self._session(timeout_seconds, allow_file_requests=False))
                except Exception:
                    stack.close()
                    raise
                if eligible:
                    if turn.proc is None:
                        stack.close()
                        raise RuntimeError("Antigravity ACP process was not tracked.")
                    turn.channel = _Continuation(stack, session, request, turn.proc)
                else:
                    one_shot_stack = stack

            if self._turn_stopped(turn):
                raise RuntimeError("Antigravity ACP request was cancelled.")
            session_id = str(session.get("sessionId") or "").strip()
            if not reusing:
                selection, suffix_effort, chosen = model_selection(session, model)
                if selection is not None:
                    try:
                        selected = request(*selection)
                        if isinstance(selected, dict) and isinstance(selected.get("configOptions"), list):
                            session = {**session, "configOptions": selected["configOptions"]}
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        logger.warning("%s model selection for %r failed; using the session default: %s", self.label, model, exc)
                        chosen = ""
                        turn.setup_ok = False
                elif model and model != self.placeholder_model and not chosen:
                    logger.warning("%s does not offer model %r; using the session default.", self.label, model)
                    turn.setup_ok = False
                turn.model = chosen
                effort = suffix_effort or turn.effort
                levels = _option_values(_config_option(session, "thought_level"))
                if effort and effort in levels:
                    try:
                        request("session/set_config_option",
                                {"sessionId": session_id, "configId": "thought_level", "value": effort})
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        logger.warning("%s thought_level %r failed; using the session default: %s", self.label, effort, exc)
                        turn.setup_ok = False
                # Neither case below is a setup failure: a model without that level runs at its own
                # default in every fresh session too, so a parked session stays equivalent and may be
                # reused. Only a failed RPC leaves the state unknown.
                elif effort and not levels:
                    # A fixed reasoning budget (the Orchestrator models offer no thought_level at all):
                    # expected for every effort Hermes sends, so not worth a warning.
                    logger.debug("%s model %r has a fixed reasoning budget; ignoring effort %r.",
                                 self.label, chosen or model, effort)
                elif effort:
                    logger.warning("%s does not offer thought_level %r; using the session default.", self.label, effort)
                # Pin the session mode to "default" (ask-before-edits) whenever agy offers it:
                # the mode is the only mechanical brake on agy's native tools — in "accept-edits"
                # they edit without asking anyone — and the session would otherwise inherit
                # whatever mode the user's own agy settings default to. There is no tools-off
                # mode in agy's ACP surface (verified live against 1.5.25: default/accept-edits/plan),
                # so this pin plus refusing ACP fs/permission requests is the strongest setting
                # available; the prompt line above remains a second, weaker layer.
                mode_option = _config_option(session, "mode")
                if mode_option is not None and "default" in _option_values(mode_option) \
                        and mode_option.get("currentValue") != "default":
                    try:
                        request("session/set_config_option",
                                {"sessionId": session_id, "configId": "mode", "value": "default"})
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        logger.warning("%s mode pin to 'default' failed; session mode stays %r: %s",
                                       self.label, mode_option.get("currentValue"), exc)
                        turn.setup_ok = False
            if timing_enabled():
                logger.info("%s timing session+selection=%.3fs", self.label, time.perf_counter() - session_started)
            limit = max_prompt_bytes()
            prompt_bytes = _utf8_len(prompt_text)
            parts = split_prompt(prompt_text, limit - _PART_HEADER_RESERVE) if prompt_bytes > limit else [prompt_text]
            if len(parts) > 1:
                logger.info("%s prompt is %d bytes, over the %d-byte single-message limit; sending it in %d parts",
                            self.label, prompt_bytes, limit, len(parts))
            if timing_enabled():
                logger.info("%s timing reuse=%s prompt_bytes=%d parts=%d",
                            self.label, str(reusing).lower(), prompt_bytes, len(parts))
            usages: list[Any] = []
            ack_started = time.perf_counter()
            for index, part in enumerate(parts[:-1], 1):
                if self._turn_stopped(turn):
                    raise RuntimeError("Antigravity ACP request was cancelled.")
                ack_text: list[str] = []
                ack = request("session/prompt", {"sessionId": session_id, "prompt": [
                    {"type": "text", "text": _part_header(index, len(parts)) + part}]},
                    text_parts=ack_text, reasoning_parts=[])
                usages.append(ack.get("usage") if isinstance(ack, dict) else None)
                # The part only counts as delivered if agy answered with the expected ACK;
                # a truncated or refused part used to pass silently and the final answer
                # then quietly lacked the middle of the request.
                if f"ACK {index}" not in "".join(ack_text):
                    turn.ack_ok = False
                    logger.warning("%s part %d of %d was not ACKed (reply: %.120s); "
                                   "the answer may be based on an incomplete request.",
                                   self.label, index, len(parts), "".join(ack_text))
            # Hermes is told only the last part's prompt (see _merge_part_usage), so log what the
            # ACK parts consumed: otherwise a full resend's real cost never shows up anywhere.
            ack_usages = [usage for usage in usages if isinstance(usage, dict)]
            if ack_usages:
                logger.info("%s %d ACK part(s) used %d prompt tokens that Hermes' usage does not count",
                            self.label, len(ack_usages), sum(_prompt_tokens(usage) for usage in ack_usages))
            if timing_enabled() and usages:
                logger.info("%s timing ack_parts=%d %.3fs", self.label, len(usages), time.perf_counter() - ack_started)
            final = parts[-1] if len(parts) == 1 else _part_header(len(parts), len(parts)) + parts[-1]
            if self._turn_stopped(turn):
                raise RuntimeError("Antigravity ACP request was cancelled.")
            streaming = turn.events is not None
            text_parts: list[str] = _LiveParts(turn.events.put, "content", turn.streamed_content) if streaming else []
            reasoning_parts: list[str] = _LiveParts(turn.events.put, "reasoning_content") if streaming else []
            prompt_started = time.perf_counter()
            result = request("session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": final}]},
                             text_parts=text_parts, reasoning_parts=reasoning_parts)
            if timing_enabled():
                logger.info("%s timing final_prompt=%.3fs", self.label, time.perf_counter() - prompt_started)
            if streaming:
                text_parts.flush_pending()
                reasoning_parts.flush_pending()
            turn.result = dict(result) if isinstance(result, dict) else {}
            if usages:
                turn.result["usage"] = _merge_part_usage([*usages, turn.result.get("usage")])
            if turn.timed_out and not self._cancelled:
                raise TimeoutError(timeout_text)
            success = True
            return "".join(text_parts), _strip_unfinished_tool_markup("".join(reasoning_parts))
        except Exception as exc:
            if turn.timed_out and not self._cancelled:
                raise TimeoutError(timeout_text) from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()
                with contextlib.suppress(RuntimeError):
                    timer.join()
            if one_shot_stack is not None:
                one_shot_stack.close()
            elif not success:
                self._close_turn_channel(turn)

    def _create_chat_completion(self, *, stream: bool = False, **kwargs: Any) -> Any:
        kwargs["messages"] = _project_tool_results(kwargs.get("messages"))
        if tools := kwargs.get("tools"):
            kwargs["tools"] = [_with_execute_code_hint(tool) for tool in tools]
        offered = _tool_names(kwargs.get("tools"), kwargs.get("tool_choice"))
        scope = kwargs.pop("agy_session_scope", "")
        turn = _Turn(effort=normalize_effort(kwargs.pop("reasoning_effort", None)),
                     tools=offered, nonce=secrets.token_hex(4) if offered else "",
                     scope=scope if isinstance(scope, str) and scope.strip() else "")
        return self._stream(turn, kwargs) if stream else self._complete(turn, kwargs)

    @staticmethod
    def _valid_tool_call(call: Any, tools: frozenset[str], nonce: str = "") -> bool:
        function = getattr(call, "function", None)
        if getattr(function, "name", "") not in tools:
            return False
        try:
            arguments = json.loads(getattr(function, "arguments", "") or "")
        except (TypeError, ValueError, RecursionError):
            return False
        if not isinstance(arguments, dict):
            return False
        if nonce:
            if arguments.pop(_NONCE_KEY, None) != nonce:
                return False
            # Strip the marker so Hermes tools never receive it. If the call object
            # turns out immutable the marker stays in the string; tools receive one
            # extra unknown argument, which is the lesser failure.
            with contextlib.suppress(Exception):
                function.arguments = json.dumps(arguments)
        return True

    def _complete(self, turn: _Turn, kwargs: dict[str, Any]) -> Any:
        full_messages = list(kwargs.get("messages") or [])
        digest_model = kwargs.get("model")
        digest_tools = kwargs.get("tools")
        digest_choice = kwargs.get("tool_choice")
        saved = self._detach_idle()
        if saved is not None:
            tail = self._continuation_tail(saved, full_messages, turn, kwargs)
            if tail is None:
                self._close_channel(saved)
            else:
                with self._active_process_lock:
                    stopped = turn.stopped or self._cancelled
                    if not stopped:
                        turn.channel = saved
                        turn.proc = saved.proc
                if stopped:
                    self._close_channel(saved)
                    raise RuntimeError("Antigravity ACP request was cancelled.")
                kwargs = dict(kwargs)
                kwargs["messages"] = tail
        token = _TURN.set(turn)
        turn_started = time.perf_counter()
        try:
            try:
                completion = super()._create_chat_completion(stream=False, **kwargs)
            except BaseException:
                self._close_turn_channel(turn)
                raise
        finally:
            _TURN.reset(token)
            if timing_enabled():
                logger.info("%s timing turn_total=%.3fs", self.label, time.perf_counter() - turn_started)
        completion.usage = _usage(turn.result.get("usage"))
        choice = completion.choices[0]
        message = choice.message
        calls = list(message.tool_calls or [])
        valid = [call for call in calls if self._valid_tool_call(call, turn.tools, turn.nonce)]
        if len(valid) != len(calls):
            message.tool_calls = valid
        _uniquify_call_ids(valid, full_messages)
        if message.content:
            message.content = _strip_unfinished_tool_markup(message.content) or None
        if message.content and message.tool_calls and _SELF_TALK.search(message.content):
            reasoning = "\n".join(part for part in (getattr(message, "reasoning_content", None), message.content) if part)
            message.reasoning = message.reasoning_content = reasoning
            message.content = None
        choice.finish_reason = ("tool_calls" if message.tool_calls else
                                _FINISH_REASONS.get(str(turn.result.get("stopReason") or ""), "stop"))

        turn.reusable = False
        channel = turn.channel
        ids = [_call_fields(call)[0] for call in valid]
        if (channel is not None and turn.ack_ok and turn.setup_ok and not turn.timed_out
                and valid and len(valid) == len(calls) and all(ids) and len(set(ids)) == len(ids)):
            visible_content = ("".join(turn.streamed_content) + (message.content or "")).strip()
            expected = [*full_messages, {"role": "assistant", "content": visible_content, "tool_calls": valid}]
            digest = self._continuation_digest(expected, scope=turn.scope, model=digest_model,
                                               effort=turn.effort, tools=digest_tools, tool_choice=digest_choice)
            channel.count = len(expected)
            channel.digest = digest
            channel.call_ids = tuple(ids)
            turn.reusable = bool(digest)
        if turn.events is None:
            if turn.reusable:
                self._park_channel(turn)
            else:
                self._close_turn_channel(turn)
        return completion

    def _stream(self, turn: _Turn, kwargs: dict[str, Any]) -> Any:
        """Lazy OpenAI chunk stream over the synchronous ACP request running on one worker."""
        events = turn.events = queue.SimpleQueue()

        def run() -> None:
            try:
                events.put(self._complete(turn, kwargs))
            except BaseException as exc:  # the consumer owns the exception; no worker traceback noise
                events.put(exc)

        worker = threading.Thread(target=contextvars.copy_context().run, args=(run,), daemon=True)
        worker.start()
        finished = False
        try:
            while True:
                event = events.get()
                if isinstance(event, BaseException):
                    raise event
                if not isinstance(event, tuple):
                    completion = event
                    choice = completion.choices[0]
                    content = choice.message.content
                    if content:
                        yield self._stream_chunk(kwargs, "content", content)
                        choice.message.content = None
                    reasoning = getattr(choice.message, "reasoning_content", None)
                    if reasoning:
                        yield self._stream_chunk(kwargs, "reasoning_content", reasoning)
                        choice.message.reasoning_content = None
                        choice.message.reasoning = None
                    try:
                        from agent.acp_openai_bridge import completion_to_stream_chunks
                    except Exception:  # Hermes moved the bridge: degrade to one final chunk
                        logger.warning("%s could not import completion_to_stream_chunks; "
                                       "ending the stream with a local final chunk.", self.label)
                        yield from self._fallback_stream_chunks(completion)
                        finished = True
                        return
                    yield from completion_to_stream_chunks(completion)
                    finished = True
                    return
                field, text = event
                yield self._stream_chunk(kwargs, field, text)
        finally:
            parked = bool(finished and turn.reusable and self._park_channel(turn))
            with self._active_process_lock:
                turn.stopped = True
                proc = turn.proc if turn.proc in self._active_processes else None
            if not parked:
                self._close_turn_channel(turn)
                if proc is not None:
                    self._terminate_process(proc)
            worker.join(timeout=3)
            if not parked:
                # The worker can still be inside checkout when the first cleanup runs;
                # after the join, atomically claim any late-bound channel once more.
                self._close_turn_channel(turn)
                with self._active_process_lock:
                    proc = turn.proc if turn.proc in self._active_processes else None
                if proc is not None:
                    self._terminate_process(proc)

    def _fallback_stream_chunks(self, completion: Any) -> Any:
        """One closing chunk carrying the tool calls and finish reason, used only when
        Hermes' ``completion_to_stream_chunks`` bridge cannot be imported. Content and
        reasoning were already streamed live by the time this runs."""
        choice = completion.choices[0]
        message = choice.message
        delta = SimpleNamespace(role="assistant", content=None, reasoning_content=None,
                                tool_calls=list(message.tool_calls or []) or None)
        yield SimpleNamespace(model=getattr(completion, "model", None) or self.placeholder_model,
                              usage=getattr(completion, "usage", None),
                              choices=[SimpleNamespace(index=0, delta=delta,
                                                       finish_reason=choice.finish_reason or "stop")])

    def _stream_chunk(self, kwargs: dict[str, Any], field: str, text: str) -> Any:
        delta = SimpleNamespace(role="assistant", content=text if field == "content" else None,
                                reasoning_content=text if field == "reasoning_content" else None,
                                tool_calls=None)
        return SimpleNamespace(model=kwargs.get("model") or self.placeholder_model, usage=None,
                               choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)])
