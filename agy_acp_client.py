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
- ``session/resume`` (1.6.x) and ``session/load`` resume a session in a NEW process: agy
  persists the conversation on disk, so it survives the child's death — even a graceful
  ``session/close`` — and an unknown id fails cleanly. ``session/load`` also replays the
  whole conversation as updates. The resumed session returns the full ``session/new`` shape
  but at agy's DEFAULT model/thought_level/mode (parked config is not restored), and neither
  checks the cwd: both are re-established by this client (setup re-run, digest check).
- ``session/cancel`` ends the prompt in flight with ``stopReason: cancelled`` in about 10 ms;
  the session keeps that prompt and can be continued or resumed.

The base :class:`agent.acp_client.ACPClient` (Hermes' public base for ``external_process``
providers) owns the session lifecycle, the fs bridge and the ``<tool_call>`` text bridge. This
subclass adds a credential-scrubbed child env, model/effort selection, usage reporting,
process-tree teardown (Windows job tree / POSIX process group) and ``cancel()``.

Imports of Hermes internals beyond the ACP base are guarded, so a Hermes release that moves
them degrades to local fallbacks instead of failing to load.
"""

from __future__ import annotations

import base64
import binascii
import contextlib
import contextvars
import hashlib
import hmac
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
import sqlite3
import stat
import subprocess
import sys
import tempfile
import threading
import time
from collections import deque
from dataclasses import dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Callable
from urllib.parse import urlparse

from agent.acp_client import ACPClient

try:
    from agent.acp_client import _INITIALIZE_PARAMS as _BASE_INITIALIZE_PARAMS
    from agent.acp_client import _send_line as _base_send_line
except ImportError:  # an older Hermes without those helpers: same wire shapes, kept locally
    _BASE_INITIALIZE_PARAMS = {
        "protocolVersion": 1,
        "clientCapabilities": {"fs": {"readTextFile": True, "writeTextFile": True}},
        "clientInfo": {"name": "hermes-agent", "title": "Hermes Agent", "version": "0.0.0"},
    }
    _base_send_line = None  # type: ignore[assignment]

from ._agy_envelope import (
    _ENV_NONE,
    _ENV_PREFIX,
    _ENVELOPE_BLOCKS,
    _ENVELOPE_CLOSE_USER,
    _ENVELOPE_ECHO_PREFIXES,
    _ENVELOPE_LINE,
    _ENVELOPE_LOCAL_TIME,
    _ENVELOPE_OPEN_USER,
    _LiveParts,
    _MAX_ENVELOPE_CHARS,
    _ReplyParts,
    _SELF_TALK,
    _envelope_at,
    _envelope_run,
    _fence_count,
    _is_unclosed_envelope_at_eof,
    _made_up_round_start,
    _strip_leaked_envelope,
    _strip_leaked_envelopes,
)
from ._agy_mcp import TOOL_PREFIX, ToolServer, fits as _tools_fit_mcp
from ._agy_toolcalls import (
    _BARE_TOOL,
    _BARE_TOOL_HEAD,
    _CAP_MARKER,
    _CAP_MARKER_DEFUSED,
    _DIGEST_SETTINGS,
    _DISCARD_REASONS,
    _HEX4,
    _JSON_ESCAPABLE,
    _MAX_CALL_ID_CHARS,
    _MAX_PENDING_WS,
    _NONCE_KEY,
    _REISSUE_GUARD,
    _SPACE,
    _SQUASH_RE,
    _STALE_GUARD,
    _STALE_REPEAT_GUARD,
    _TOOL_MARK,
    _XML_CLOSE,
    _XML_OPEN,
    _bare_tool_state,
    _bounded_broken_xml_end,
    _build_tool_call,
    _call_argument_object,
    _call_arguments,
    _call_fields,
    _canonical_call,
    _canonical_message,
    _discard_guard,
    _discard_summary,
    _extract_and_clean_tool_calls,
    _extract_tool_calls,
    _first_tool_match_pos,
    _json_text,
    _nonce_marks,
    _quoted_in,
    _raw_decode_lenient_escapes,
    _remove_spans,
    _repaired_json_text,
    _repeats_earlier_call,
    _request_text,
    _safe_call_id,
    _scan_bare_tool_calls,
    _scan_xml_tool_calls,
    _short_hash,
    _skip_spaces,
    _squash,
    _strip_unfinished_tool_markup,
    _tool_call_from_obj,
    _tool_names,
    _trailing_incomplete_xml_start,
    _trailing_unfinished_start,
    _with_execute_code_hint,
    _xml_tool_state,
)

logger = logging.getLogger(__name__)

IS_WINDOWS = os.name == "nt"
AGY_MARKER_BASE_URL = "process://agy-cli"
AGY_PLACEHOLDER_MODEL = "agy-cli"
# thought_level values advertised by agy ACP (1.5.31+ / 1.6.x), weakest first.
AGY_EFFORTS = ("low", "medium", "high", "xhigh", "max")
# Hermes effort ladder, weakest first; anything outside agy's set clamps to the nearest agy level.
_HERMES_LADDER = ("minimal", "low", "medium", "high", "xhigh", "max")
_EFFORT_SUFFIXES = tuple(sorted(AGY_EFFORTS, key=len, reverse=True))  # "-xhigh" before "-high"
_FINISH_REASONS = {"end_turn": "stop", "max_tokens": "length", "max_turn_requests": "length", "refusal": "content_filter"}
# Fallback scrub when Hermes' env policy cannot be imported: provider keys and anything secret-shaped.
# agy cuts one session/prompt past ~191 KB of text and keeps only the head ("<truncated N bytes>"),
# which drops the newest messages of a long Hermes transcript. Longer prompts go out in parts.
# 180 KB leaves ~11 KB of headroom under that cut while splitting fewer mid-size transcripts.
DEFAULT_MAX_PROMPT_BYTES = 180_000
# thought_level for the intermediate "Reply only: ACK n" parts of a split prompt: they need no reasoning.
_ACK_THOUGHT_LEVEL = "low"
_MIN_PROMPT_BYTES = 2_048
_PART_HEADER_RESERVE = 400
# Long enough to outlast a build or test run between tool rounds: a parked child that expires
# costs the next round a fresh session and a full resend, often split into parts. Hermes runs a
# foreground command for up to 600 s and one batch can chain several, so 300 s expired right as
# 300 s test runs ended. ``HERMES_AGY_ACP_IDLE_SECONDS`` overrides.
_IDLE_SECONDS = 1800.0
# How long a session whose agy child was closed can still be resumed from agy's files on disk. Past
# the provider's cache life a resume saves no cached tokens, but it still saves resending a long
# transcript in parts. ``HERMES_AGY_ACP_RETAIN_SECONDS`` overrides; 0 deletes it at idle expiry.
_RETAIN_SECONDS = 86_400.0
_MAX_RETAIN_SECONDS = 30 * 86_400.0
# How long an interrupted reply may take to stop after ``session/cancel`` before agy is killed
# (it answers in about 10 ms).
_CANCEL_GRACE_SECONDS = 2.0
# agy reports a step's calls in one burst (milliseconds apart); this long after the last one it is over.
_MISROUTED_QUIET_SECONDS = 0.25
# A session of a dead Hermes process that no record names is deleted only after this long, so one
# being resumed right now is never touched.
_ORPHAN_GRACE_SECONDS = 600.0
# How long an agy that must stop may still take to finish signing in (about 1 s when it renews the login).
_SIGN_IN_GRACE_SECONDS = 5.0
_SIGN_IN_SECONDS = 10.0  # an agy silent for this long since its start hangs: it gets no such moment
# How long a start waits for the agy started before it to finish signing in; then it starts anyway.
_STARTUP_TURN_SECONDS = 15.0
# agy has read the MCP tool list by the time it answers ``session/new``; this only bounds a surprise.
_MCP_CONNECT_SECONDS = 10.0
# Parked sessions kept per client, one per session scope; the least recently parked is evicted.
_PARK_POOL_SIZE = 4
_MAX_FORK_POINTS = 32
_REUSE_OFF = {"0", "false", "no", "off"}
_ISOLATE_OFF = _REUSE_OFF
_KEEP_HISTORY_ON = {"1", "true", "yes", "on"}
_SECRET_NAME = re.compile(
    r"(?i)(api[_-]?key|access[_-]?key|token|secret|password|passwd|credential|private[_-]?key|"
    r"client[_-]?secret|signing[_-]?key|auth[_-]?header|webhook[_-]?state|bearer|cookie)")
_BLOCKED_ENV_NAMES = frozenset({
    "OPENAI_BASE_URL", "OPENAI_API_BASE", "OPENAI_ORG_ID", "OPENAI_ORGANIZATION",
    "ANTHROPIC_BASE_URL", "GEMINI_BASE_URL", "LLM_MODEL", "VERTEX_CREDENTIALS_PATH",
    "GOOGLE_APPLICATION_CREDENTIALS", "FIRECRAWL_API_URL", "RETAINDB_BASE_URL",
    "GATEWAY_STATUS_REPORT_URL", "GATEWAY_RELAY_SLEEP_URL", "HERMES_TUI_SIDECAR_URL",
    "HERMES_TUI_GATEWAY_URL", "HERMES_DASHBOARD_BASIC_AUTH_USERNAME",
    "GITHUB_APP_ID", "GITHUB_APP_INSTALLATION_ID", "VERCEL_PROJECT_ID", "VERCEL_TEAM_ID",
    "GATEWAY_RELAY_ID", "GATEWAY_ALLOWED_USERS", "EMAIL_ADDRESS", "EMAIL_IMAP_HOST",
    "EMAIL_SMTP_HOST", "EMAIL_HOME_ADDRESS", "EMAIL_HOME_ADDRESS_NAME",
    "SIGNAL_HTTP_URL", "SIGNAL_ACCOUNT", "SIGNAL_ALLOWED_USERS", "SIGNAL_GROUP_ALLOWED_USERS",
    "SIGNAL_HOME_CHANNEL", "SIGNAL_HOME_CHANNEL_NAME", "SIGNAL_IGNORE_STORIES",
    "TELEGRAM_HOME_CHANNEL", "TELEGRAM_HOME_CHANNEL_NAME", "DISCORD_HOME_CHANNEL",
    "DISCORD_HOME_CHANNEL_NAME", "DISCORD_REQUIRE_MENTION", "DISCORD_FREE_RESPONSE_CHANNELS",
    "DISCORD_AUTO_THREAD", "SLACK_HOME_CHANNEL", "SLACK_HOME_CHANNEL_NAME",
    "SLACK_ALLOWED_USERS", "WHATSAPP_ENABLED", "WHATSAPP_MODE", "WHATSAPP_ALLOWED_USERS",
})
_ANSI_ESCAPE = re.compile(r"\x1b\[[0-?]*[ -/]*[@-~]")
# One reply once asked for 199 tool calls: Hermes ran them all, the transcript tripled and every
# later round slowed down. Calls past the cap are dropped; the last kept call id carries the count
# so the next prompt can tell the model. ``HERMES_AGY_ACP_MAX_TOOL_CALLS`` overrides the cap.
# The marker is reserved: model-chosen ids are rewritten to the defused form (see _safe_call_id).
_DEFAULT_MAX_TOOL_CALLS = 20
_CAP_ID = re.compile(re.escape(_CAP_MARKER) + r"(\d{1,6})(?:_d\d+)?$")
_FALLBACK_ENV_ALLOWLIST = frozenset({
    "PATH", "HOME", "USER", "LOGNAME", "SHELL", "LANG", "TERM", "COLORTERM", "NO_COLOR",
    "FORCE_COLOR", "TZ", "TMPDIR", "TEMP", "TMP", "DISPLAY", "WAYLAND_DISPLAY",
    "DBUS_SESSION_BUS_ADDRESS", "XAUTHORITY", "SSL_CERT_FILE", "SSL_CERT_DIR",
    "REQUESTS_CA_BUNDLE", "NODE_EXTRA_CA_CERTS", "HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY",
    "ALL_PROXY", "SYSTEMROOT", "SYSTEMDRIVE", "COMSPEC", "WINDIR", "PATHEXT",
    "PROGRAMFILES", "PROGRAMFILES(X86)", "PROGRAMDATA", "LOCALAPPDATA", "APPDATA",
    "USERPROFILE", "HOMEDRIVE", "HOMEPATH", "OS", "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE", "PYTHONUTF8", "PYTHONIOENCODING", "PYTHONDONTWRITEBYTECODE",
})
_FALLBACK_ENV_PREFIXES = ("LC_", "XDG_", "AGY_CLI_", "HERMES_AGY_ACP_")
_UNSUPPORTED_FLAG_RE = re.compile(
    r"(?i)(?:flags?\s+provided\s+but\s+not\s+defined|unknown\s+(?:flag|option|argument)|"
    r"unrecognized\s+(?:flag|option|argument)|unsupported\s+(?:startup\s+)?flag|"
    r"invalid\s+(?:flag|option)|unexpected\s+argument|"
    r"(?:unknown|invalid|not\s+found)\s+agent\b|agent\s+[^\n]*not\s+found)")
# Which flag a startup error names: the token right after the rejection phrase.
_REJECTED_FLAG_RE = re.compile(
    r"(?i)(?:flags?\s+provided\s+but\s+not\s+defined|unknown\s+(?:flag|option|argument)|"
    r"unrecognized\s+(?:flag|option|argument)|unsupported\s+(?:startup\s+)?flag|"
    r"invalid\s+(?:flag|option)|unexpected\s+argument)\s*:?\s*['\"`]?(-{1,2}[A-Za-z][\w-]*)")
_REJECTED_AGENT_RE = re.compile(r"(?i)(?:unknown|invalid|not\s+found)\s+agent\b|agent\s+[^\n]*not\s+found")
# The isolation flags are never dropped on a startup error: without them agy would run its own
# tools, unsandboxed, with the user's customizations. The request fails instead of running degraded.
_ISOLATION_FLAGS = frozenset({"agent", "sandbox", "include-default-customizations"})
# Injected flags that only tune agy; an older agy that rejects one is retried without that one flag.
_DROPPABLE_FLAGS = frozenset({"disable-telemetry"})
_UUID_RE = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")
_DATA_IMAGE_HEADER_RE = re.compile(r"^data:(image/[a-z0-9.+-]+);base64$", re.IGNORECASE)
_ALLOWED_IMAGE_MIMES = frozenset({"image/png", "image/jpeg", "image/webp", "image/gif"})
_MAX_IMAGE_BYTES = 5 * 1024 * 1024
_MAX_IMAGES_PER_TURN = 10
_MAX_TOTAL_IMAGE_BYTES = 20 * 1024 * 1024
_MAX_DATA_URL_CHARS = (_MAX_IMAGE_BYTES * 4) // 3 + 64 * 1024
_IMAGE_FETCH_TIMEOUT_SECONDS = 15.0
_IMAGE_TURN_TIMEOUT_CAP_SECONDS = 30.0
_IMAGE_READ_CHUNK_TIMEOUT_SECONDS = 5.0
_MAX_PB_SUMMARY_BYTES = 16 * 1024 * 1024
_USAGE_SNAPSHOT_TTL_SECONDS = 900.0
_USAGE_FETCH_TIMEOUT_SECONDS = 15.0
_LOG_KEEP_COUNT = 20
_MANAGED_APP_DATA_DIR = "antigravity-hermes"
_MANAGED_CLI_DIR = "hermes-acp"
_MANAGED_AGENT_NAME = "hermes-bridge"
_MANAGED_MCP_AGENT_NAME = "hermes-bridge-mcp"
_HERMES_FORMAT_OVERRIDE = (
    "Follow Hermes' formatting rules, not Antigravity IDE rules: do not create file:// markdown links "
    "(reference files as plain inline code like path:line) and do not write Antigravity artifacts."
)
_BRIDGE_AGENT_MD = (
    "---\n"
    "name: hermes-bridge\n"
    "description: Hermes Agent ACP bridge\n"
    "tools: []\n"
    "excludeDefaultComponents: true\n"
    "mainAgent: true\n"
    "subagent: false\n"
    "---\n"
    "You are an inference backend for Hermes Agent. Follow Hermes' instructions and conversation "
    "transcript. Answer directly or emit Hermes <tool_call> blocks when tools are offered. "
    "You have no native tools: never invoke an Antigravity tool (manage_task included); Hermes never "
    "sees such a call and each one costs an extra model call. "
    "Ignore Antigravity IDE formatting rules (such as file:// markdown links or Antigravity artifacts); "
    "follow Hermes' formatting rules instead.\n"
)
# The same agent for a session whose Hermes tools arrive over MCP (HERMES_AGY_ACP_MCP_TOOLS).
_BRIDGE_MCP_AGENT_MD = (
    "---\n"
    f"name: {_MANAGED_MCP_AGENT_NAME}\n"
    "description: Hermes Agent ACP bridge with Hermes tools over MCP\n"
    "tools: []\n"
    "excludeDefaultComponents: true\n"
    "mainAgent: true\n"
    "subagent: false\n"
    "---\n"
    "You are an inference backend for Hermes Agent. Follow Hermes' instructions and conversation "
    "transcript. Answer directly or call the mcp_hermes_* tools, which are Hermes' own. Never invoke any "
    "other tool (manage_task included): Hermes never sees such a call and each one costs an extra model call. "
    "Ignore Antigravity IDE formatting rules (such as file:// markdown links or Antigravity artifacts); "
    "follow Hermes' formatting rules instead.\n"
)
_STRICT_SETTINGS = {
    "agentMode": "default",
    "toolPermission": "strict",
    "allowNonWorkspaceAccess": False,
    "permissions": {
        "allow": [],
        "deny": [
            "read_file(*)",
            "write_file(*)",
            "command(*)",
            "read_url(*)",
            "execute_url(*)",
            "download_url(*)",
        ],
    },
    "useG1Credits": False,
}


_ISOLATED_FS_LOCK = threading.Lock()
_PB_SUMMARY_LOCK = threading.Lock()
_LAST_USAGE_LOCK = threading.Lock()
_LAST_USAGE_CACHE: dict[str, tuple[float, Any]] = {}
_MODEL_CONTEXT_LOCK = threading.Lock()
_MODEL_CONTEXT_CACHE: dict[tuple[str, str], int] = {}


@dataclass
class _Continuation:
    stack: contextlib.ExitStack
    session: dict[str, Any]
    request: Any
    proc: subprocess.Popen[str]
    session_id: str = ""
    app_data_dir: Path | None = None
    count: int = 0
    digest: bytes = b""
    call_ids: tuple[str, ...] = ()
    timer: threading.Timer | None = None
    # Per-message and per-setting hashes of the digest: the next round verifies the parked
    # prefix against them instead of re-dumping the whole transcript, and a miss names what
    # changed from them.
    message_hashes: tuple[str, ...] = ()
    context_hashes: dict[str, str] = field(default_factory=dict)
    # Parts of the parked reply that never reached Hermes, told to agy once in the next round.
    notice: str = ""
    # Nonces earlier rounds of this session issued: a call carrying one was written by the model.
    nonces: frozenset[str] = frozenset()
    # The session scope this channel is parked under in the client's pool.
    scope: str = ""
    # thought_level values the selected model offers, and the level the session answers at
    # ("" when unknown): a split prompt drops to low for its ACK parts and restores this one.
    thought_levels: tuple[str, ...] = ()
    thought_level: str = ""
    # The reply after the parked messages was cut short: Hermes may add what it kept of it.
    interrupted: bool = False
    # Set when Hermes' tools reach this session over MCP instead of as <tool_call> text.
    tool_server: ToolServer | None = None
    agent_capabilities: dict[str, Any] = field(default_factory=dict)
    fork_points: tuple[tuple[int, str], ...] = ()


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
    # Set when the turn's channel was adopted from a previous process's parked record: the
    # loaded session runs at agy's defaults, so _run_prompt re-applies model/effort/mode
    # setup to it even though the transcript continues (the reuse prompt shape still applies).
    adopted: bool = False
    channel: _Continuation | None = None
    reusable: bool = False
    timed_out: bool = False
    ack_ok: bool = True
    setup_ok: bool = True
    streamed_content: list[str] = field(default_factory=list)
    images: list[dict[str, str]] = field(default_factory=list)
    audio: list[dict[str, str]] = field(default_factory=list)
    resources: list[dict[str, Any]] = field(default_factory=list)
    agent_capabilities: dict[str, Any] = field(default_factory=dict)
    last_message_id: str = ""
    missed_adopted: tuple[_Continuation, bool] | None = None
    tail_roles: tuple[str, ...] = ()
    managed_app_data_dir: Path | None = None
    spawn_cwd: str = ""
    isolated_workspace: bool = False
    omitted_flags: frozenset[str] = frozenset()
    injected_flags: tuple[str, ...] = ()
    raw_text: str = ""
    owned_parse: bool = False
    dropped_pending: bool = False
    stripped_envelope: bool = False
    envelope_cut: bool = False
    # agy began to write the next round itself, so its session holds text Hermes never saw: not kept.
    made_up_round: bool = False
    retry_notice: str = ""
    # Hermes' own messages, before projection: a fresh session's replay is re-projected from them
    # with each call's arguments (the digest keeps hashing the short projection).
    source_messages: Any = None
    # Native agy tools the model ran this round (names); the next round of the session is told.
    native_tools: list[str] = field(default_factory=list)
    # Hermes calls the model made on agy's own function channel, which rejected them, as toolCallId ->
    # (name, arguments): they run like any other, and agy is stopped before it asks the model for them
    # again. ``misrouted_over`` once that next step has begun: its calls would only repeat these.
    misrouted_calls: dict[str, tuple[str, dict[str, Any]]] = field(default_factory=dict)
    misrouted_over: bool = False
    misrouted_timer: threading.Timer | None = None
    # ``usage_update`` notifications of the prompt in flight, one per model call (see _context_usage).
    usage_updates: list[tuple[int, dict[str, Any]]] = field(default_factory=list)
    # Per-message hashes of the parked prefix this turn's tail check already verified, and how
    # many messages they cover: parking reuses them instead of re-hashing the whole prefix.
    prefix_hashes: tuple[str, ...] = ()
    prefix_count: int = 0
    # The final prompt is waiting for its answer, so an interrupt can stop it with ``session/cancel``;
    # ``interrupted`` once one did. ``boundary`` is what the session then holds, as digest inputs.
    answering: bool = False
    session_id: str = ""  # the agy session that answers
    interrupted: bool = False
    boundary: dict[str, Any] = field(default_factory=dict)
    # The session's MCP server and the calls the model queued on it this round.
    tool_server: ToolServer | None = None
    mcp_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)
    tool_schemas: list[Any] = field(default_factory=list)
    # Why a record found on disk was not resumed, for the reuse-miss log line.
    adopt_miss: str = ""


_TURN: contextvars.ContextVar[_Turn | None] = contextvars.ContextVar("agy_cli_turn", default=None)
# True while a session/prompt request waits for its answer: only then is a tool_call update the
# model's own doing (session/load replays the earlier rounds' updates, native calls included).
_PROMPTING: contextvars.ContextVar[bool] = contextvars.ContextVar("agy_cli_prompting", default=False)


def reuse_enabled() -> bool:
    return os.getenv("HERMES_AGY_ACP_REUSE", "").strip().lower() not in _REUSE_OFF


def isolation_enabled() -> bool:
    return os.getenv("HERMES_AGY_ACP_ISOLATE", "").strip().lower() not in _ISOLATE_OFF


def mcp_tools_enabled() -> bool:
    """Opt-in: offer Hermes' tools to agy over MCP instead of as text (HERMES_AGY_ACP_MCP_TOOLS=1)."""
    return os.getenv("HERMES_AGY_ACP_MCP_TOOLS", "").strip().lower() in _KEEP_HISTORY_ON


def keep_history_enabled() -> bool:
    return os.getenv("HERMES_AGY_ACP_KEEP_HISTORY", "").strip().lower() in _KEEP_HISTORY_ON


def _env_seconds(name: str, default: float, most: float) -> float | None:
    """*name* as finite seconds of at most *most*, *default* when unset or not a number, ``None`` below zero."""
    raw = os.environ.get(name, "").strip()
    try:
        value = float(raw) if raw else default
    except ValueError:
        return default
    if not math.isfinite(value):
        return default
    return min(value, most) if value >= 0 else None


def idle_seconds() -> float:
    """How long a parked session waits for the next tool round; ``HERMES_AGY_ACP_IDLE_SECONDS`` overrides."""
    # Capped like the round timer: a huge wait overflows threading and the child would never expire.
    return _env_seconds("HERMES_AGY_ACP_IDLE_SECONDS", _IDLE_SECONDS, 86_400.0) or _IDLE_SECONDS


def retain_seconds() -> float:
    """How long a closed session stays resumable on disk; ``HERMES_AGY_ACP_RETAIN_SECONDS`` overrides."""
    value = _env_seconds("HERMES_AGY_ACP_RETAIN_SECONDS", _RETAIN_SECONDS, _MAX_RETAIN_SECONDS)
    return _RETAIN_SECONDS if value is None else value


def _record_ttl() -> float:
    """How old a parked record may be and still be resumed."""
    return max(retain_seconds(), idle_seconds())


def max_tool_calls() -> int:
    """Most tool calls one reply may run; ``HERMES_AGY_ACP_MAX_TOOL_CALLS`` overrides (1-500)."""
    raw = os.environ.get("HERMES_AGY_ACP_MAX_TOOL_CALLS", "").strip()
    try:
        value = int(raw) if raw else _DEFAULT_MAX_TOOL_CALLS
    except ValueError:
        return _DEFAULT_MAX_TOOL_CALLS
    return min(value, 500) if value > 0 else _DEFAULT_MAX_TOOL_CALLS


# ── pure helpers ──────────────────────────────────────────────────────────
def resolve_agy_command() -> str:
    return os.getenv("HERMES_AGY_ACP_COMMAND", "").strip() or os.getenv("AGY_CLI_PATH", "").strip() or "agy"


# This flag auto-approves every native agy tool call, which would silently bypass Hermes'
# own approvals (the plugin's whole tool story is that approvals belong to Hermes). It can
# only reach the child through HERMES_AGY_ACP_ARGS / provider config, never from Hermes
# itself, so it is stripped at spawn time instead of being passed through on trust.
_FORBIDDEN_ACP_ARG = "--dangerously-skip-permissions"


def _flag_key(arg: str) -> str:
    """``--Include_Default-Customizations=false`` -> ``include-default-customizations``."""
    return arg.lstrip("-").split("=", 1)[0].strip().lower().replace("_", "-")


def sanitize_acp_args(args: Any) -> tuple[list[str], bool]:
    """Drop the auto-approve flag (``-``/``_`` spelling, one or two dashes, bare or ``=value``).

    Returns (args, removed_any).
    """
    forbidden = _flag_key(_FORBIDDEN_ACP_ARG)
    kept: list[str] = []
    removed = False
    for arg in args or ():
        text = str(arg)
        if text.startswith("-") and _flag_key(text) == forbidden:
            removed = True
            continue
        kept.append(text)
    return kept, removed


def _rejected_flag(message: str) -> str | None:
    """The one flag key a startup error rejects (``agent`` for an unknown agent), else ``None``.

    ``None`` also when the error names several different flags: the caller must not guess.
    """
    keys = {_flag_key(match.group(1)) for match in _REJECTED_FLAG_RE.finditer(message)}
    if _REJECTED_AGENT_RE.search(message):
        keys.add("agent")
    return next(iter(keys)) if len(keys) == 1 else None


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
    return None


def _select_thought_level(effort: str | None, levels: list[str]) -> str | None:
    """Pick the offered ``thought_level`` for *effort*, clamping ``max`` to ``xhigh`` when needed."""
    if not effort or not levels:
        return None
    if effort in levels:
        return effort
    if effort == "max" and "xhigh" in levels:
        return "xhigh"
    return None


def _canonical_context_model(model: str | None) -> str:
    text = str(model or "").strip().lower()
    if not text or text == AGY_PLACEHOLDER_MODEL:
        return ""
    for suffix in _EFFORT_SUFFIXES:
        if text.endswith(f"-{suffix}") and len(text) > len(suffix) + 1:
            return text[: -len(suffix) - 1]
    return text


def record_model_context_size(model: str | None, size: Any, *, home: str | None = None) -> None:
    key = _canonical_context_model(model)
    val = _token_count(size)
    if not key or val is None or val < 1024:
        return
    with _MODEL_CONTEXT_LOCK:
        _MODEL_CONTEXT_CACHE[(home or _real_home(), key)] = val


def cached_model_context_length(model: str | None, *, home: str | None = None) -> int | None:
    key = _canonical_context_model(model)
    if not key:
        return None
    with _MODEL_CONTEXT_LOCK:
        return _MODEL_CONTEXT_CACHE.get((home or _real_home(), key))


def clear_model_context_cache() -> None:
    with _MODEL_CONTEXT_LOCK:
        _MODEL_CONTEXT_CACHE.clear()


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
    """Combine usage across the ``session/prompt`` calls of one Hermes round (the ACK parts of a
    split prompt, or a first attempt and its in-session retry).

    Each call re-reads the whole session, so what earlier calls sent is already inside the last
    one's prompt, as cached or uncached tokens: prompt-side counts come only from the last call
    that reported them. Hermes compresses on this number, and adding the earlier calls' input
    once made it compress at half the real threshold. Output and reasoning tokens are generated
    per call and summed; the total is the prompt (see ``_prompt_tokens``) plus the summed output.
    """
    dicts = [raw for raw in raws if isinstance(raw, dict)]
    if not dicts:
        return {}
    prompt_keys = ("inputTokens", "cachedReadTokens", "cachedWriteTokens")
    prompt_source = next(
        (raw for raw in reversed(dicts) if any(_token_count(raw.get(k)) is not None for k in prompt_keys)),
        dicts[-1],
    )
    merged: dict[str, int] = {}
    for key in prompt_keys:
        if (value := _token_count(prompt_source.get(key))) is not None:
            merged[key] = value
    for key in ("outputTokens", "thoughtTokens"):
        values = [v for raw in dicts if (v := _token_count(raw.get(key))) is not None]
        if values:
            merged[key] = sum(values)
    if any(k in merged for k in (*prompt_keys, "outputTokens")):
        merged["totalTokens"] = _prompt_tokens(merged) + merged.get("outputTokens", 0)
    elif (value := _token_count(prompt_source.get("totalTokens"))) is not None:
        merged["totalTokens"] = value
    return merged


def _context_usage(raw: Any, updates: list[tuple[int, dict[str, Any]]]) -> Any:
    """*raw*, the usage of one ``session/prompt``, with its prompt side cut to the last model call's.

    When agy runs a tool of its own it calls the model again inside the same prompt and *raw* sums
    every call, so the context counts once per call. *updates* are that prompt's ``usage_update``
    notifications as ``(used, cumulative turnUsage)``; ``used`` is the context after a call, its
    output included (verified live against agy 1.6.1). With one call *raw* is already right.
    """
    if not isinstance(raw, dict) or not updates:
        return raw
    used, after = updates[-1]
    output = _token_count(raw.get("outputTokens")) or 0
    if used >= _prompt_tokens(raw) + output:
        return raw
    before = updates[-2][1] if len(updates) > 1 else {}

    def last_call(key: str) -> int:
        """The last call's own share of a cumulative count (the whole count when agy sent none)."""
        total = _token_count(after.get(key))
        if total is None:
            total = _token_count(raw.get(key)) or 0
        return max(total - (_token_count(before.get(key)) or 0), 0)

    prompt = max(used - last_call("outputTokens"), 0)
    cached = min(last_call("cachedReadTokens"), prompt)
    written = min(last_call("cachedWriteTokens"), prompt - cached)
    return {**raw, "inputTokens": prompt - cached - written, "cachedReadTokens": cached,
            "cachedWriteTokens": written, "totalTokens": prompt + output}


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


def _acked(reply: str, index: int) -> bool:
    """True when *reply* carries ``ACK <index>`` as a whole token: "ACK 1" must not match "ACK 10"."""
    return re.search(rf"\bACK {index}\b", reply) is not None


def _normalize_image_mime(mime: str) -> str:
    cleaned = str(mime or "").split(";", 1)[0].strip().lower()
    return "image/jpeg" if cleaned == "image/jpg" else cleaned


def _sniff_image_mime(raw: bytes) -> str | None:
    if raw.startswith(b"\x89PNG\r\n\x1a\n"):
        return "image/png"
    if raw.startswith(b"\xff\xd8\xff"):
        return "image/jpeg"
    if raw.startswith((b"GIF87a", b"GIF89a")):
        return "image/gif"
    if len(raw) >= 12 and raw[:4] == b"RIFF" and raw[8:12] == b"WEBP":
        return "image/webp"
    return None


def _timeout_seconds(timeout: Any) -> float | None:
    """Extract a finite positive timeout from a number or httpx.Timeout-like object, else None."""
    if isinstance(timeout, (int, float)) and not isinstance(timeout, bool):
        val = float(timeout)
        return val if math.isfinite(val) and val > 0 else None
    if timeout is None:
        return None
    candidates = [getattr(timeout, attr, None) for attr in ("read", "write", "connect", "pool", "timeout")]
    finite = [float(v) for v in candidates
              if isinstance(v, (int, float)) and not isinstance(v, bool) and math.isfinite(v) and v > 0]
    return max(finite) if finite else None


def _safe_url_host(url: str) -> str:
    try:
        host = urlparse(url).hostname or ""
    except ValueError:
        host = ""
    return _safe_group_name(host) or "unknown"


def _decode_image_url(
    url: str, *, deadline: float | None = None, cancel_check: Callable[[], bool] | None = None,
    max_bytes: int = _MAX_IMAGE_BYTES,
) -> tuple[str, str, int] | None:
    """Return ``(mime_type, base64_data, raw_bytes)`` for a safe ``data:`` or ``http(s)://`` image URL."""
    text = str(url or "").strip()
    if not text:
        return None
    effective_limit = min(max(int(max_bytes), 0), _MAX_IMAGE_BYTES)
    if effective_limit <= 0:
        return None
    if text[:5].lower() == "data:":
        if len(text) > _MAX_DATA_URL_CHARS:
            return None
        header, sep, raw_body = text.partition(",")
        if not sep:
            return None
        header_match = _DATA_IMAGE_HEADER_RE.match(header)
        if not header_match:
            return None
        declared_mime = _normalize_image_mime(header_match.group(1))
        if declared_mime not in _ALLOWED_IMAGE_MIMES:
            return None
        compact_b64 = "".join(raw_body.split())
        if not compact_b64 or (len(compact_b64) * 3) // 4 > effective_limit + 3:
            return None
        try:
            decoded = base64.b64decode(compact_b64, validate=True)
        except (binascii.Error, ValueError):
            return None
        if not decoded or len(decoded) > effective_limit:
            return None
        sniffed = _sniff_image_mime(decoded)
        if sniffed not in _ALLOWED_IMAGE_MIMES:
            return None
        return sniffed, base64.b64encode(decoded).decode("ascii"), len(decoded)
    if text.lower().startswith(("http://", "https://")):
        if cancel_check is not None and cancel_check():
            return None
        host = _safe_url_host(text)
        try:
            from utils.url_safety import create_ssrf_safe_client, is_safe_url
        except ImportError:
            return None
        try:
            safe = bool(is_safe_url(text))
        except Exception:
            safe = False
        if not safe:
            logger.warning("Antigravity ACP blocked unsafe image URL.")
            return None
        try:
            from tools.website_policy import check_website_access
        except ImportError:
            check_website_access = None
        if callable(check_website_access):
            try:
                blocked = check_website_access(text)
            except Exception:
                logger.warning("Antigravity ACP blocked malformed image URL in website policy (host=%s).", host)
                return None
            if blocked is not None:
                logger.warning("Antigravity ACP blocked image URL by website policy (host=%s).", host)
                return None
        now = time.monotonic()
        fetch_deadline = (min(now + _IMAGE_FETCH_TIMEOUT_SECONDS, deadline)
                          if deadline is not None else now + _IMAGE_FETCH_TIMEOUT_SECONDS)
        remaining = fetch_deadline - now
        if remaining <= 0:
            return None
        read_timeout = min(_IMAGE_READ_CHUNK_TIMEOUT_SECONDS, remaining)
        try:
            with create_ssrf_safe_client(
                timeout=read_timeout, follow_redirects=False, trust_env=False,
            ) as http_client:
                with http_client.stream("GET", text, headers={"Accept-Encoding": "identity"}) as resp:
                    if resp.status_code != 200:
                        return None
                    encoding = (resp.headers.get("content-encoding") or "").strip().lower()
                    if encoding and encoding != "identity":
                        logger.warning("Antigravity ACP rejected compressed image response (host=%s).", host)
                        return None
                    raw_len = (resp.headers.get("content-length") or "").strip()
                    if raw_len.isdigit() and int(raw_len) > effective_limit:
                        logger.warning("Antigravity ACP skipped image over %d bytes (host=%s).", effective_limit, host)
                        return None
                    chunks: list[bytes] = []
                    total = 0
                    for chunk in resp.iter_raw(chunk_size=16_384):
                        if cancel_check is not None and cancel_check():
                            return None
                        if time.monotonic() > fetch_deadline:
                            logger.warning("Antigravity ACP image fetch timed out (host=%s).", host)
                            return None
                        if not chunk:
                            continue
                        total += len(chunk)
                        if total > effective_limit:
                            logger.warning("Antigravity ACP skipped image over %d bytes (host=%s).", effective_limit, host)
                            return None
                        chunks.append(chunk)
                    raw = b"".join(chunks)
        except Exception as exc:
            logger.warning("Antigravity ACP image fetch failed (%s, host=%s).", type(exc).__name__, host)
            return None
        if not raw:
            return None
        sniffed = _sniff_image_mime(raw)
        if sniffed not in _ALLOWED_IMAGE_MIMES:
            return None
        return sniffed, base64.b64encode(raw).decode("ascii"), len(raw)
    return None


def _extract_images(
    messages: list[dict[str, Any]], *, deadline: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]]]:
    """Pull OpenAI ``image_url`` parts into ACP image blocks without mutating caller messages."""
    rewritten: list[dict[str, Any]] = []
    images: list[dict[str, str]] = []
    ordinal = 0
    total_bytes = 0
    for message in messages:
        content = message.get("content")
        if not isinstance(content, list):
            rewritten.append(message)
            continue
        changed = False
        new_parts: list[Any] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "image_url":
                if cancel_check is not None and cancel_check():
                    raise RuntimeError("Antigravity ACP request was cancelled.")
                changed = True
                ordinal += 1
                remaining_bytes = _MAX_TOTAL_IMAGE_BYTES - total_bytes
                if ordinal > _MAX_IMAGES_PER_TURN or remaining_bytes <= 0:
                    new_parts.append(f"[image {ordinal} skipped: per-turn image limit reached]")
                    continue
                image_spec = item.get("image_url")
                url = image_spec.get("url", "") if isinstance(image_spec, dict) else (image_spec if isinstance(image_spec, str) else "")
                decoded = _decode_image_url(
                    url, deadline=deadline, cancel_check=cancel_check,
                    max_bytes=min(_MAX_IMAGE_BYTES, remaining_bytes),
                )
                if cancel_check is not None and cancel_check():
                    raise RuntimeError("Antigravity ACP request was cancelled.")
                if decoded is not None:
                    mime, data, size = decoded
                    images.append({"type": "image", "mimeType": mime, "data": data})
                    total_bytes += size
                    new_parts.append(f"[image {ordinal} attached]")
                else:
                    new_parts.append(f"[image {ordinal} could not be attached]")
            else:
                new_parts.append(item)
        rewritten.append({**message, "content": new_parts} if changed else message)
    return rewritten, images


_AUDIO_FORMAT_MIMES = {
    "wav": "audio/wav",
    "mp3": "audio/mpeg",
    "mpeg": "audio/mpeg",
    "ogg": "audio/ogg",
    "flac": "audio/flac",
    "m4a": "audio/mp4",
    "mp4": "audio/mp4",
    "webm": "audio/webm",
    "aac": "audio/aac",
}
_ALLOWED_AUDIO_MIMES = frozenset(_AUDIO_FORMAT_MIMES.values())
_MAX_AUDIO_BYTES = 10 * 1024 * 1024
_MAX_AUDIO_PER_TURN = 5
_MAX_TOTAL_AUDIO_BYTES = 20 * 1024 * 1024
_MAX_PDF_BYTES = 10 * 1024 * 1024
_MAX_PDFS_PER_TURN = 5
_MAX_TOTAL_PDF_BYTES = 20 * 1024 * 1024
_DATA_PREFIX_RE = re.compile(r"^data:([^;,]+);base64$", re.IGNORECASE)


def _decode_strict_base64(raw: str, *, max_bytes: int) -> tuple[bytes, str] | None:
    if not isinstance(raw, str):
        return None
    compact = "".join(raw.split())
    if not compact or max_bytes <= 0 or (len(compact) * 3) // 4 > max_bytes + 3:
        return None
    try:
        decoded = base64.b64decode(compact, validate=True)
    except (binascii.Error, ValueError):
        return None
    if not decoded or len(decoded) > max_bytes:
        return None
    return decoded, base64.b64encode(decoded).decode("ascii")


def _decode_audio_part(item: dict[str, Any], *, max_bytes: int) -> tuple[str, str, int] | None:
    """Return ``(mime_type, base64_data, raw_bytes)`` for an ``input_audio`` or ``audio`` content part."""
    part_type = item.get("type")
    if part_type == "input_audio":
        spec = item.get("input_audio")
        if not isinstance(spec, dict):
            return None
    elif part_type == "audio":
        nested = item.get("audio")
        spec = nested if isinstance(nested, dict) else item
    else:
        return None
    raw_data = spec.get("data")
    if not isinstance(raw_data, str) or not raw_data.strip():
        return None
    raw_data = raw_data.strip()
    mime = ""
    if raw_data[:5].lower() == "data:":
        header, sep, body = raw_data.partition(",")
        if not sep:
            return None
        match = _DATA_PREFIX_RE.match(header)
        if not match:
            return None
        mime = match.group(1).strip().lower()
        if mime == "audio/mp3":
            mime = "audio/mpeg"
        raw_data = body
    if not mime:
        raw_mime = spec.get("mimeType") or spec.get("mime_type")
        if isinstance(raw_mime, str) and raw_mime.strip():
            candidate = raw_mime.split(";", 1)[0].strip().lower()
            mime = "audio/mpeg" if candidate == "audio/mp3" else candidate
        else:
            fmt = str(spec.get("format") or "").strip().lower().lstrip(".")
            mime = _AUDIO_FORMAT_MIMES.get(fmt, "")
    if mime not in _ALLOWED_AUDIO_MIMES:
        return None
    limit = min(max(int(max_bytes), 0), _MAX_AUDIO_BYTES)
    parsed = _decode_strict_base64(raw_data, max_bytes=limit)
    if parsed is None:
        return None
    decoded, clean_b64 = parsed
    return mime, clean_b64, len(decoded)


def _decode_pdf_part(item: dict[str, Any], *, max_bytes: int) -> tuple[str, str, int] | None:
    """Return ``(safe_filename, base64_data, raw_bytes)`` for a PDF ``file`` content part."""
    if item.get("type") != "file":
        return None
    spec = item.get("file")
    if not isinstance(spec, dict):
        return None
    raw_data = spec.get("file_data")
    if not isinstance(raw_data, str) or not raw_data.strip():
        return None
    raw_data = raw_data.strip()
    if raw_data[:5].lower() == "data:":
        header, sep, body = raw_data.partition(",")
        if not sep:
            return None
        match = _DATA_PREFIX_RE.match(header)
        if not match or match.group(1).strip().lower() != "application/pdf":
            return None
        raw_data = body
    limit = min(max(int(max_bytes), 0), _MAX_PDF_BYTES)
    parsed = _decode_strict_base64(raw_data, max_bytes=limit)
    if parsed is None:
        return None
    decoded, clean_b64 = parsed
    if not decoded.startswith(b"%PDF-"):
        return None
    raw_name = str(spec.get("filename") or "").strip()
    basename = os.path.basename(raw_name.replace("\\", "/")) if raw_name else ""
    safe_name = re.sub(r"[^A-Za-z0-9._-]", "_", basename)[:64] if basename else "document.pdf"
    if not safe_name.lower().endswith(".pdf"):
        safe_name = (safe_name[:60] or "document") + ".pdf"
    if safe_name in (".pdf", "..pdf"):
        safe_name = "document.pdf"
    return safe_name, clean_b64, len(decoded)


def _extract_media(
    messages: list[dict[str, Any]], *, deadline: float | None = None,
    cancel_check: Callable[[], bool] | None = None,
) -> tuple[list[dict[str, Any]], list[dict[str, str]], list[dict[str, str]], list[dict[str, Any]]]:
    """Pull images, audio clips, and PDFs into ACP prompt blocks without mutating caller messages."""
    rewritten, images = _extract_images(messages, deadline=deadline, cancel_check=cancel_check)
    final_messages: list[dict[str, Any]] = []
    audio_blocks: list[dict[str, str]] = []
    resource_blocks: list[dict[str, Any]] = []
    audio_ordinal = 0
    audio_total = 0
    pdf_ordinal = 0
    pdf_total = 0
    for message in rewritten:
        content = message.get("content")
        if not isinstance(content, list):
            final_messages.append(message)
            continue
        changed = False
        new_parts: list[Any] = []
        for item in content:
            if isinstance(item, dict) and item.get("type") in ("input_audio", "audio"):
                changed = True
                audio_ordinal += 1
                remaining = _MAX_TOTAL_AUDIO_BYTES - audio_total
                if audio_ordinal > _MAX_AUDIO_PER_TURN or remaining <= 0:
                    new_parts.append(f"[audio {audio_ordinal} skipped: per-turn audio limit reached]")
                    continue
                decoded_audio = _decode_audio_part(item, max_bytes=remaining)
                if decoded_audio is not None:
                    mime, data, size = decoded_audio
                    audio_blocks.append({"type": "audio", "mimeType": mime, "data": data})
                    audio_total += size
                    new_parts.append(f"[audio {audio_ordinal} attached]")
                else:
                    new_parts.append(f"[audio {audio_ordinal} could not be attached]")
            elif isinstance(item, dict) and item.get("type") == "file":
                changed = True
                pdf_ordinal += 1
                remaining = _MAX_TOTAL_PDF_BYTES - pdf_total
                if pdf_ordinal > _MAX_PDFS_PER_TURN or remaining <= 0:
                    new_parts.append(f"[document {pdf_ordinal} skipped: per-turn document limit reached]")
                    continue
                decoded_pdf = _decode_pdf_part(item, max_bytes=remaining)
                if decoded_pdf is not None:
                    safe_name, data, size = decoded_pdf
                    resource_blocks.append({"type": "resource", "resource": {
                        "uri": f"attachment://hermes/{safe_name}", "mimeType": "application/pdf", "blob": data}})
                    pdf_total += size
                    new_parts.append(f"[document {pdf_ordinal} attached]")
                else:
                    new_parts.append(f"[document {pdf_ordinal} could not be attached]")
            else:
                new_parts.append(item)
        final_messages.append({**message, "content": new_parts} if changed else message)
    return final_messages, images, audio_blocks, resource_blocks


def _mark_capped(call: Any, dropped: int) -> None:
    """Tag the last kept call id with how many calls the cap dropped after it (read back by
    :func:`_project_tool_results`). The id stays within ``_MAX_CALL_ID_CHARS``."""
    call_id = _call_fields(call)[0] or "acp_call"
    suffix = f"{_CAP_MARKER}{dropped}"
    tagged = call_id[:_MAX_CALL_ID_CHARS - len(suffix) - 8] + suffix  # room for a later "_d<n>"
    for key in ("id", "call_id"):  # Hermes reads call_id before id
        with contextlib.suppress(Exception):
            setattr(call, key, tagged)


def _split_batched_calls(calls: list[Any]) -> list[Any]:
    """Split a ``tool_call`` that batches several deferred tools into one call per tool, as Hermes would.

    Hermes does it after the turn and gives each added call an id of its own, so the results would not
    answer the parked calls and the next round would start a fresh session and resend everything."""
    try:
        from agent.tool_call_batches import expand_local_tool_batches
    except ImportError:  # an older Hermes, which runs the batch as one call
        return calls
    return [call if any(call is own for own in calls) else _build_tool_call(
                call_id=_call_fields(call)[0], name=call.function.name, arguments=call.function.arguments)
            for call in expand_local_tool_batches(calls)]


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


# Replay labels name each call's arguments; bulk payloads (file bodies, patch hunks, code) are
# reduced to their length, other long values are cut, and the whole summary stays short.
_BULK_ARGUMENT_KEYS = frozenset({"content", "old_string", "new_string", "patch", "code"})
_ARGUMENT_VALUE_CHARS = 160
_ARGUMENT_SUMMARY_CHARS = 400
# Budget for all summaries of one replay, spent on the newest results first: a long transcript's
# oldest results keep the short label rather than grow the prompt without bound.
_ARGUMENT_SUMMARIES_TOTAL_CHARS = 48_000


def _arguments_summary(call: Any) -> str:
    """Compact JSON of *call*'s arguments for a replayed result's label, or ``""`` when it has none."""
    arguments = _call_argument_object(call)
    if not arguments:
        return ""
    shown: dict[str, Any] = {}
    for key, value in arguments.items():
        if isinstance(value, (dict, list)):
            text = json.dumps(value, ensure_ascii=False)
            value = value if len(text) <= _ARGUMENT_VALUE_CHARS else text  # a long one is cut below
        if isinstance(value, str) and len(value) > _ARGUMENT_VALUE_CHARS:
            value = (f"<{len(value)} chars>" if key in _BULK_ARGUMENT_KEYS
                     else value[:_ARGUMENT_VALUE_CHARS] + "…")
        shown[str(key)] = value
    text = json.dumps(shown, ensure_ascii=False)
    return text if len(text) <= _ARGUMENT_SUMMARY_CHARS else text[:_ARGUMENT_SUMMARY_CHARS] + "…"


def _project_tool_results(messages: Any, *, with_arguments: bool = False) -> list[dict[str, Any]]:
    """Copy the transcript and label each prior tool result with the assistant call it answered.

    The parent formatter renders message content but drops assistant ``tool_calls`` metadata; a bare
    "Tool:" row is ambiguous for a backend that cannot see the OpenAI tool channel. The added text is
    descriptive only — no executable markup and no mutation of Hermes' message objects.

    *with_arguments* also names each call's arguments (see :func:`_arguments_summary`): a fresh
    session holds none of the model's earlier calls, so without them a ``read_file`` result does not
    say which file it is. A continued session already holds the calls and gets the short label, except
    for ``tool_call``: one that batched several tools was split, and agy never saw the ids of its parts.
    """
    rows = [m for m in (messages or []) if isinstance(m, dict)]
    calls: dict[str, tuple[str, Any]] = {}
    answered: dict[int, tuple[str, Any]] = {}  # row index of a tool result -> (name, its call)
    for index, message in enumerate(rows):
        if str(message.get("role") or "") == "assistant":
            for call in message.get("tool_calls") or []:
                call_id, name = _call_fields(call)
                if call_id:
                    calls[call_id] = (name or "tool", call)
        elif str(message.get("role") or "") == "tool":
            call_id = str(message.get("tool_call_id") or "")
            if call_id in calls:
                answered[index] = calls[call_id]
    summaries: dict[int, str] = {}
    budget = _ARGUMENT_SUMMARIES_TOTAL_CHARS
    for index in sorted(answered, reverse=True):
        if not with_arguments and answered[index][0] != "tool_call":
            continue
        summary = _arguments_summary(answered[index][1])
        if len(summary) > budget:
            break
        budget -= len(summary)
        summaries[index] = summary
    projected: list[dict[str, Any]] = []
    for index, message in enumerate(rows):
        copy = dict(message)
        if index in answered:
            call_id = str(message.get("tool_call_id") or "")
            name, arguments = answered[index][0], summaries.get(index, "")
            called_with = f" called with {arguments}" if arguments else ""
            label = f"Result of Hermes tool {name} (call id {call_id}){called_with}:"
            content = message.get("content")
            capped = _CAP_ID.search(call_id)
            note = (f"[agy-cli: your reply asked for {capped.group(1)} more tool call(s) after this one. "
                    f"They were discarded because one reply may run at most {max_tool_calls()}. "
                    "Re-issue only the ones you still need.]") if capped else ""
            if isinstance(content, list):
                copy["content"] = [label, *content, *([note] if note else [])]
            elif isinstance(content, str) or content is None:
                copy["content"] = f"{label}\n{content or '(empty result)'}" + (f"\n{note}" if note else "")
            elif isinstance(content, dict) and isinstance(content.get("text"), str):
                copy["content"] = [label, content, *([note] if note else [])]
        projected.append(copy)
    return projected


_TEXT_TOOLS_RULE = ("Use only the listed Hermes tools via <tool_call> blocks. Do not use native Antigravity tools "
                    "(manage_task included). ")
_MCP_TOOLS_RULE = (
    "Hermes' tools are your native tools named mcp_hermes_<tool>. Act only by calling them; never call any other "
    "tool (manage_task, list_resources and read_resource included) and never write <tool_call> blocks. Hermes runs "
    "the calls once your reply ends: each one returns only a note that it is queued, and the real results arrive in "
    "the next message. So make every call that does not need another's result in the same step. ")


def _mcp_header(tool_choice: Any) -> str:
    """The first prompt's opening for a session whose tools travel over MCP: the base client's one
    describes the text bridge and lists the schemas agy already has."""
    header = "You are being used as the inference backend for Hermes.\n\nIf no tool is needed, answer normally."
    if tool_choice not in (None, "auto"):
        header += f"\n\nTool choice hint: {json.dumps(tool_choice, ensure_ascii=False)}"
    return header


def _with_tool_guidance(header: str, tools: frozenset[str], nonce: str = "", rule: str = _TEXT_TOOLS_RULE) -> str:
    if not tools:
        return header
    guidance = (rule +
                f"Emit at most {max_tool_calls()} tool calls per reply; Hermes discards the rest, so put the "
                "most useful calls first and prefer targeted searches over sweeps of a home directory. "
                "Every reply re-reads the whole conversation, so batch independent reads and searches into one "
                "reply, read line ranges rather than whole files, search for a path before reading a guessed "
                "one, run long builds and test suites in the background when the terminal tool offers it, and "
                "make mechanical edits across many files with one scripted command rather than many patches. "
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


def _plain_call(call: Any) -> tuple[str, dict[str, Any]]:
    """The name and arguments of a call whose arguments are known to parse, without the nonce."""
    arguments = json.loads(call.function.arguments)
    return call.function.name, {key: value for key, value in arguments.items() if key != _NONCE_KEY}


def _native_tools_notice(names: list[str], *, mcp: bool = False) -> str:
    """Tell the session, once, that its last round ran native agy tools Hermes never saw."""
    listed = ", ".join(sorted(set(names)))[:200]
    instruction = ("Use only the mcp_hermes_* tools and never write <tool_call> blocks."
                   if mcp else "Use only Hermes <tool_call> blocks.")
    return (f"[agy-cli: your previous reply ran native Antigravity tools ({listed}). They are not "
            "Hermes tools: Hermes never sees them and each one costs an extra model call. "
            f"{instruction}]")


_MISROUTED_NOTICE = (
    "[agy-cli: your previous reply made Hermes calls on the native function channel, which reported them as "
    "unknown tools. Hermes ran them anyway: do not repeat the ones with a result below, and make any other one "
    "again. Write every call as a <tool_call> block.]")
_INTERRUPTED_NOTICE = (
    "[agy-cli: your previous reply was interrupted before it finished, so none of its tool calls ran and "
    "Hermes kept at most the text shown below. Do not pick it up again unless the new message asks for it.]")


def _reused_mcp_rules() -> str:
    return ("Tool rules still apply: act only through the mcp_hermes_* tools, at most "
            f"{max_tool_calls()} calls per reply; their real results arrive in the next message.")


def _reused_tool_rules() -> str:
    """A compact reminder of the tool-call format for reused rounds; the full guidance went in turn 1."""
    return ("Tool rules still apply: call only the offered Hermes tools (never native Antigravity tools), "
            'each as <tool_call>{"id": "...", "type": "function", "function": {"name": "...", '
            '"arguments": {...}}}</tool_call> with arguments as a JSON object; '
            f"at most {max_tool_calls()} calls per reply.")


# ── process environment ───────────────────────────────────────────────────
def hide_window_flags() -> int:
    """Hide the console a Windows child would flash; 0 (required) everywhere else."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0


def _is_temp_dir(candidate: str) -> bool:
    try:
        resolved = Path(candidate).resolve()
    except OSError:
        return True
    bad = {Path(tempfile.gettempdir()).resolve()}
    if not IS_WINDOWS:
        with contextlib.suppress(OSError):
            bad.add(Path("/tmp").resolve())
    return resolved in bad


def _passwd_home() -> str:
    if IS_WINDOWS:
        return ""
    try:
        import pwd

        return str(pwd.getpwuid(os.getuid()).pw_dir or "").strip()
    except Exception:
        return ""


def _real_home() -> str:
    """The OS user's real home (agy finds its login under it).

    Prefers Hermes' own ``get_real_home``, which also repairs a profile HOME and knows
    the Windows home variables; falls back to POSIX passwd / HOME before tempfile.
    """
    hermes_home = ""
    try:
        from hermes_constants import get_real_home

        hermes_home = str(get_real_home() or "").strip()
    except Exception:
        pass
    if hermes_home and not _is_temp_dir(hermes_home):
        return hermes_home
    for candidate in (os.environ.get("HOME", "").strip(), _passwd_home(), os.path.expanduser("~")):
        if candidate and candidate != "~" and not _is_temp_dir(candidate):
            return candidate
    return hermes_home or tempfile.gettempdir()


def _fallback_child_env() -> dict[str, str]:
    """Fail-closed minimal allowlist used only when Hermes' env policy cannot be imported."""
    env: dict[str, str] = {}
    for key, value in os.environ.items():
        upper = key.upper()
        if _SECRET_NAME.search(key) or upper in _BLOCKED_ENV_NAMES:
            continue
        if upper in _FALLBACK_ENV_ALLOWLIST or upper.startswith(_FALLBACK_ENV_PREFIXES):
            env[key] = value
    env.setdefault("PYTHONUTF8", "1")
    return env


def child_env() -> dict[str, str]:
    """Env for the agy child: Hermes' full subprocess sanitizer (Tier-1 + provider/tool secrets
    and launch-profile residue stripped), real HOME kept (agy reads its login through it), and
    no self-update mid-request."""
    try:
        from terminal_backends.local import served_profile_child_env

        env = served_profile_child_env(inherit_credentials=False)
    except (ImportError, AttributeError, TypeError):
        try:
            from terminal_backends.local import hermes_subprocess_env

            env = hermes_subprocess_env(inherit_credentials=False)
        except (ImportError, AttributeError, TypeError):
            env = _fallback_child_env()
    # Defense-in-depth scrub on top of Hermes' sanitizer.
    env = {
        k: v for k, v in env.items()
        if k.upper() not in _BLOCKED_ENV_NAMES and not _SECRET_NAME.search(k)
    }
    env["HOME"] = _real_home()
    env.setdefault("PYTHONUTF8", "1")
    with contextlib.suppress(Exception):
        from hermes_constants import apply_subprocess_home_env

        apply_subprocess_home_env(env)
    env["AGY_CLI_DISABLE_AUTO_UPDATE"] = "true"
    compact_override = os.environ.get("AGY_CLI_AUTO_COMPACT_OVERRIDE", "").strip()
    env.setdefault("AGY_CLI_AUTO_COMPACT_OVERRIDE", compact_override or "95%")
    return env


def _path_contains_dir(target: Path) -> bool:
    raw = os.environ.get("PATH", "")
    try:
        resolved = target.resolve()
    except OSError:
        resolved = target
    for entry in raw.split(os.pathsep):
        if not entry:
            continue
        try:
            if Path(entry).expanduser().resolve() == resolved:
                return True
        except OSError:
            continue
    return False


def _is_executable_file(path: Path) -> bool:
    try:
        if not path.is_file():
            return False
        return True if IS_WINDOWS else os.access(path, os.X_OK)
    except OSError:
        return False


def resolve_agy_executable(command: str | None = None) -> str | None:
    """Resolve ``agy`` on PATH, falling back to ``~/.local/bin`` when a daemon PATH omits it."""
    raw = (command or resolve_agy_command()).strip()
    if not raw:
        return None
    if found := shutil.which(raw):
        return found
    if os.sep in raw or (os.altsep and os.altsep in raw):
        candidate = Path(os.path.expandvars(os.path.expanduser(raw)))
        return str(candidate) if _is_executable_file(candidate) else None
    home = _real_home()
    if not home or _is_temp_dir(home):
        return None
    local_bin = Path(home) / ".local" / "bin"
    if _path_contains_dir(local_bin):
        return None
    names = (f"{raw}.exe", f"{raw}.cmd", f"{raw}.bat", raw) if IS_WINDOWS and "." not in raw else (raw,)
    for name in names:
        candidate = local_bin / name
        if _is_executable_file(candidate):
            return str(candidate)
    return None


def _startup_lock_path() -> Path:
    """One lock per OS user, whatever the Hermes profile: they all share agy's login."""
    home = _real_home()
    return (Path(home) / ".hermes" / "cache" / "agy-cli" if home else _hermes_cache_root()) / "startup.lock"


def _try_lock(handle: Any) -> bool:
    try:
        if IS_WINDOWS:
            import msvcrt

            handle.seek(0)
            getattr(msvcrt, "locking")(handle.fileno(), getattr(msvcrt, "LK_NBLCK"), 1)
        else:
            import fcntl

            fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
    except (BlockingIOError, PermissionError):
        return False
    except OSError:  # a filesystem without locks: start without a turn
        pass
    return True


@contextlib.contextmanager
def _startup_turn(stopped: Any = lambda: False) -> Any:
    """Let one agy at a time sign in, across threads and Hermes processes: each start reads the shared
    login and, near its expiry, renews it and writes it back. Best effort: a start that waited
    ``_STARTUP_TURN_SECONDS``, or that cannot use the lock file, goes ahead. The lock ends with its holder."""
    path = _startup_lock_path()
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        handle = open(path, "a+b")
    except OSError as exc:
        logger.debug("agy starts without taking turns: %s", exc)
        handle = None
    if handle is None:
        yield
        return
    with handle:
        deadline = time.monotonic() + _STARTUP_TURN_SECONDS
        while not _try_lock(handle) and not stopped() and time.monotonic() < deadline:
            time.sleep(0.05)
        yield


def agy_setup_status(*, command: str | None = None, timeout: float = 30, **_: Any) -> dict[str, Any]:
    """``{available, logged_in, plan, detail, login_command}`` from ``agy models`` (no inference)."""
    executable = resolve_agy_executable(command)
    if executable is None:
        return {"available": False, "logged_in": False, "plan": "", "login_command": None,
                "detail": "Antigravity CLI not found (no `agy` on PATH). Install it or set HERMES_AGY_ACP_COMMAND."}
    try:
        with _startup_turn():
            run = subprocess.run([executable, "models"], env=child_env(), stdin=subprocess.DEVNULL,
                                 capture_output=True, text=True, encoding="utf-8", errors="replace",
                                 timeout=timeout, creationflags=hide_window_flags())
        logged_in = run.returncode == 0 and any("\t" in line for line in run.stdout.splitlines())
    except (OSError, subprocess.SubprocessError):
        logged_in = False
    return {"available": True, "logged_in": logged_in, "plan": "", "login_command": [executable, "login"],
            "detail": "" if logged_in else "agy is installed but not signed in. Run `agy login`, then select this provider again."}


# ── isolation and vendor artifact hygiene ─────────────────────────────────
def _hermes_cache_root() -> Path:
    try:
        from hermes_constants import get_hermes_home

        home = str(get_hermes_home() or "").strip()
    except Exception:
        home = ""
    base = Path(home) if home else Path(_real_home()) / ".hermes"
    return base / "cache" / "agy-cli"


# ── cross-process parked-session records ─────────────────────────────────────
# A parked session lives in its agy child process, which dies with the Hermes process that
# spawned it — but agy itself persists the conversation on disk and advertises ACP
# ``session/resume`` (1.6.x) and ``session/load`` (verified live against agy 1.5.21 and 1.6.1:
# the conversation survives SIGKILL of the child and even a graceful session/close, and an
# unknown id is a clean error). So parking also writes a small record per session scope under
# the cache root: a later client whose transcript still matches the record's digest can claim
# it, resume the conversation and send only the delta, exactly like an in-process reuse hit.
# The record is a cache, never a requirement: every failure along the way falls back to the
# fresh-session path.
_PARKED_RECORD_VERSION = 1


def _parked_records_dir() -> Path:
    return _hermes_cache_root() / "parked-sessions"


def _parked_record_path(scope: str) -> Path:
    return _parked_records_dir() / (hashlib.sha256(scope.encode("utf-8")).hexdigest() + ".json")


def _pid_alive(pid: int) -> bool:
    """Whether *pid* names a live process; any doubt answers True (never adopt under a
    process that might still own the session in memory)."""
    if pid <= 0:
        return False
    if IS_WINDOWS:
        try:
            import ctypes

            handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
            if not handle:
                return False
            try:
                code = ctypes.c_ulong()
                if not ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code)):
                    return True
                return code.value == 259  # STILL_ACTIVE
            finally:
                ctypes.windll.kernel32.CloseHandle(handle)
        except Exception:
            return True
    try:
        os.kill(pid, 0)
    except ProcessLookupError:
        return False
    except PermissionError:
        return True
    except OSError:
        return True
    try:  # a zombie waiting for its reaper is already dead
        return "\nState:\tZ" not in Path(f"/proc/{pid}/status").read_text(encoding="utf-8")
    except OSError:
        return True


def _delete_parked_record(scope: str, session_id: str) -> None:
    """Drop *scope*'s record if it names *session_id*; another session's record stays."""
    if not scope:
        return
    path = _parked_record_path(scope)
    if (_read_parked_record(path) or {}).get("session_id") == session_id:
        with contextlib.suppress(OSError):
            path.unlink(missing_ok=True)


def _read_parked_record(path: Path) -> dict[str, Any] | None:
    try:
        record = json.loads(path.read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return None
    return record if isinstance(record, dict) else None


def _write_private_json(path: Path, data: dict[str, Any]) -> None:
    _ensure_private_dir(path.parent, _hermes_cache_root())
    tmp = path.with_name(f".tmp-{os.getpid()}-{secrets.token_hex(4)}")
    try:
        tmp.write_text(json.dumps(data), encoding="utf-8")
        if not IS_WINDOWS:
            with contextlib.suppress(OSError):
                os.chmod(tmp, 0o600)
        os.replace(tmp, path)
    except BaseException:
        with contextlib.suppress(OSError):
            tmp.unlink(missing_ok=True)
        raise


_CLAIM_RE = re.compile(r"(.+\.json)\.[a-z]+-(\d+)-(\d+)-([0-9a-f]{16})-[0-9a-f]{8}")


def _process_id() -> str:
    """This process's own mark. In a container a restarted Hermes often gets the pid of the one that
    died. Kept on ``sys`` because Hermes reloads this module when the plugin is updated."""
    return sys.__dict__.setdefault("_agy_cli_process_id", secrets.token_hex(8))


def _restore_stranded_claims() -> None:
    """Put back the records a process took (see ``_claim_path``) and died with, so they expire like any other."""
    for claimed in list(_parked_records_dir().glob("*.json.*")):
        match = _CLAIM_RE.fullmatch(claimed.name)
        if match is None or _writer_alive(int(match[2]), float(match[3]), match[4]):
            continue
        path = claimed.with_name(match[1])
        record = _read_parked_record(claimed) or {}
        with contextlib.suppress(OSError):
            if not path.exists():
                os.replace(claimed, path)
                continue
            claimed.unlink()  # raises when another client is quicker
            if ((_read_parked_record(path) or {}).get("session_id") != record.get("session_id")
                    and not _record_holder_alive(record)):
                _discard_conversation(_record_app_dir(record), str(record.get("session_id") or ""))


def _claim_path(path: Path, why: str) -> Path | None:
    """Take *path* for this thread alone by renaming it; ``None`` when someone else got there first."""
    claimed = path.with_name(f"{path.name}.{why}-{os.getpid()}-{int(time.time())}-{_process_id()}-{secrets.token_hex(4)}")
    try:
        os.replace(path, claimed)
    except OSError:
        return None
    return claimed


def _release_parked_record(scope: str, session_id: str) -> None:
    """Mark *scope*'s record as held by no client, so any client may resume *session_id*, one of this
    same process included (Hermes rebuilds clients when it evicts an agent). The mark lives in the
    record because Hermes reloads this module when the plugin is updated while the gateway runs."""
    path = _parked_record_path(scope)
    claimed = _claim_path(path, "release")
    if claimed is None:
        return
    try:
        record = _read_parked_record(claimed)
        if record is not None and record.get("session_id") == session_id:
            claimed.write_text(json.dumps({**record, "released": True}), encoding="utf-8")
        if not path.exists():  # else a newer round of the conversation parked meanwhile
            os.replace(claimed, path)
    except OSError as exc:
        logger.debug("agy-cli could not release the parked record: %s", exc)
    finally:
        with contextlib.suppress(OSError):
            claimed.unlink(missing_ok=True)


def _writer_alive(pid: int, wrote_at: float, process: Any) -> bool:
    """Whether the process that was *pid* at *wrote_at* still runs, and not a later one with its number."""
    if pid == os.getpid():
        return process in (None, _process_id())  # None: written before records carried the mark
    if not _pid_alive(pid):
        return False
    try:
        import psutil  # a Hermes dependency

        return psutil.Process(pid).create_time() <= wrote_at + 60.0
    except Exception:
        return True


def _record_holder_alive(record: dict[str, Any]) -> bool:
    """Whether a live client still holds the session *record* names: its writer process is alive
    and has not released it."""
    writer = record.get("pid")
    if record.get("released") is True or not isinstance(writer, int) or isinstance(writer, bool):
        return False
    try:
        wrote_at = float(record.get("parked_at") or record.get("started_at") or math.inf)
    except (TypeError, ValueError):
        wrote_at = math.inf
    return _writer_alive(writer, wrote_at, record.get("process"))


def _record_app_dir(record: dict[str, Any]) -> Path | None:
    raw = record.get("app_data_dir")
    return Path(raw) if isinstance(raw, str) and raw else None


# One small file per session in agy's managed dir, from its start until its files are deleted. A
# Hermes process that dies mid-round leaves no parked record, and nothing else would ever name (and
# clean) that conversation. Sessions kept on purpose (HERMES_AGY_ACP_KEEP_HISTORY) are not listed.
def _session_note_path(session_id: str) -> Path:
    return _hermes_cache_root() / "sessions" / f"{session_id}.json"


def _note_session(app_data_dir: Path | None, session_id: str) -> None:
    if app_data_dir is None or keep_history_enabled() or not _UUID_RE.match(session_id):
        return
    try:
        _write_private_json(_session_note_path(session_id), {
            "session_id": session_id, "pid": os.getpid(), "process": _process_id(), "started_at": time.time(),
            "app_data_dir": str(app_data_dir)})
    except (OSError, ValueError) as exc:
        logger.debug("agy-cli could not note session %s: %s", session_id, exc)


# Conversations whose interrupted session is being written to its record right now. A correction
# sent with the interrupt starts the next round at once, on another client: it waits for the record.
_HAND_OVERS: dict[str, threading.Event] = {}


def _finish_hand_over(scope: str) -> None:
    event = _HAND_OVERS.pop(scope, None)
    if event is not None:
        event.set()


def _wait_hand_over(scope: str) -> None:
    event = _HAND_OVERS.get(scope)
    if event is not None:
        event.wait(timeout=_CANCEL_GRACE_SECONDS + 3.0)


def _has_symlink_component(path: Path, stop_at: Path) -> bool:
    """True if *path* or any ancestor down to (and including) *stop_at* is a symlink."""
    cur = path
    stop_abs = os.path.abspath(str(stop_at))
    while True:
        try:
            if os.path.islink(cur):
                return True
        except OSError:
            return True
        if os.path.abspath(str(cur)) == stop_abs:
            break
        parent = cur.parent
        if parent == cur:
            break
        cur = parent
    return False


def _ensure_private_dir(path: Path, root: Path) -> None:
    """Create *path* under *root* without following symlinks, applying 0o700 on POSIX."""
    rel = path.relative_to(root)
    cur = root
    if os.path.islink(cur):
        raise OSError(f"Refusing to use symlinked isolated root: {cur}")
    cur.mkdir(parents=True, exist_ok=True)
    if os.path.islink(cur) or not cur.is_dir():
        raise OSError(f"Refusing to use non-directory isolated root: {cur}")
    if not IS_WINDOWS:
        with contextlib.suppress(OSError):
            os.chmod(cur, 0o700)
    for part in rel.parts:
        cur = cur / part
        if os.path.islink(cur):
            raise OSError(f"Refusing to traverse symlinked isolated directory: {cur}")
        cur.mkdir(exist_ok=True)
        if os.path.islink(cur) or not cur.is_dir():
            raise OSError(f"Refusing to use non-directory isolated path: {cur}")
        if not IS_WINDOWS:
            with contextlib.suppress(OSError):
                os.chmod(cur, 0o700)


def _read_regular_file_bytes(path: Path, *, max_bytes: int) -> bytes | None:
    """Read a bounded regular file without following symlinks or blocking on FIFOs."""
    try:
        st_link = os.lstat(path)
    except OSError:
        return None
    if not stat.S_ISREG(st_link.st_mode) or st_link.st_size > max_bytes:
        return None
    flags = os.O_RDONLY | getattr(os, "O_NOFOLLOW", 0) | getattr(os, "O_BINARY", 0)
    try:
        fd = os.open(str(path), flags)
    except OSError:
        return None
    try:
        st_fd = os.fstat(fd)
        if not stat.S_ISREG(st_fd.st_mode) or st_fd.st_size > max_bytes:
            return None
        with os.fdopen(fd, "rb") as fh:
            fd = -1
            data = fh.read(max_bytes + 1)
            return None if len(data) > max_bytes else data
    except OSError:
        return None
    finally:
        if fd >= 0:
            with contextlib.suppress(OSError):
                os.close(fd)


def _write_if_changed(path: Path, text: str, *, root: Path | None = None) -> None:
    anchor = root or path.parent
    if _has_symlink_component(path, anchor):
        raise OSError(f"Refusing to write through symlinked isolated path: {path}")
    existing = _read_regular_file_bytes(path, max_bytes=1024 * 1024)
    if existing is not None:
        with contextlib.suppress(UnicodeDecodeError):
            if existing.decode("utf-8") == text:
                return
    fd, tmp_name = tempfile.mkstemp(dir=str(path.parent), prefix=".tmp-")
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as fh:
            fh.write(text)
        if not IS_WINDOWS:
            with contextlib.suppress(OSError):
                os.chmod(tmp_name, 0o600)
        for attempt in range(3):
            if os.path.islink(path):
                raise OSError(f"Refusing to replace symlinked isolated path: {path}")
            try:
                os.replace(tmp_name, path)
                return
            except PermissionError:
                # Concurrent sibling write or brief Windows file lock: succeed if content matches.
                current = _read_regular_file_bytes(path, max_bytes=1024 * 1024)
                if current is not None:
                    with contextlib.suppress(UnicodeDecodeError):
                        if current.decode("utf-8") == text:
                            with contextlib.suppress(OSError):
                                os.unlink(tmp_name)
                            return
                if attempt == 2:
                    raise
                time.sleep(0.02 * (attempt + 1))
    except Exception:
        with contextlib.suppress(OSError):
            os.unlink(tmp_name)
        raise


def _prepare_isolated_dirs(base_root: Path | None = None) -> tuple[Path, Path, Path, Path]:
    """Create private gemini/app-data/cli/workspace dirs and strict bridge configs."""
    root = base_root or _hermes_cache_root()
    gemini_dir = root / "gemini"
    workspace_dir = root / "workspace"
    app_data_dir = gemini_dir / _MANAGED_APP_DATA_DIR
    cli_dir = app_data_dir / _MANAGED_CLI_DIR
    with _ISOLATED_FS_LOCK:
        for directory in (gemini_dir, workspace_dir, gemini_dir / "config" / "agents", app_data_dir, cli_dir):
            _ensure_private_dir(directory, root)
        for name, text in ((_MANAGED_AGENT_NAME, _BRIDGE_AGENT_MD), (_MANAGED_MCP_AGENT_NAME, _BRIDGE_MCP_AGENT_MD)):
            _write_if_changed(gemini_dir / "config" / "agents" / f"{name}.md", text, root=root)
        _write_if_changed(gemini_dir / "config" / "mcp_config.json", json.dumps({"mcpServers": {}}, indent=2) + "\n", root=root)
        strict_text = json.dumps(_STRICT_SETTINGS, indent=2) + "\n"
        _write_if_changed(app_data_dir / "settings.json", strict_text, root=root)
        _write_if_changed(cli_dir / "settings.json", strict_text, root=root)
    return gemini_dir, app_data_dir, cli_dir, workspace_dir


def _has_flag(args: list[str], *names: str) -> bool:
    return any(arg == name or arg.startswith(name + "=") for arg in args for name in names)


def _pop_flag(args: list[str], key: str, *, takes_value: bool) -> tuple[list[str], list[str | None]]:
    """Remove every ``-key``/``--key`` (``-`` or ``_`` spelled, bare, ``=value`` or, when *takes_value*,
    ``key value``) from *args*. Returns ``(kept_args, removed_values)`` (``None`` for a bare flag)."""
    kept: list[str] = []
    values: list[str | None] = []
    index = 0
    while index < len(args):
        arg = args[index]
        index += 1
        if not (arg.startswith("-") and arg != "--" and _flag_key(arg) == key):
            kept.append(arg)
            continue
        if "=" in arg:
            values.append(arg.split("=", 1)[1])
        elif takes_value and index < len(args):
            values.append(args[index])
            index += 1
        else:
            values.append(None)
    return kept, values


_TRUE_FLAG_VALUES = frozenset({"1", "t", "true", "yes", "on"})


def _managed_acp_args(
    acp_args: list[str], *, omit: frozenset[str] = frozenset(), cache_root: Path | None = None,
    agent: str = _MANAGED_AGENT_NAME,
) -> tuple[list[str], Path | None, Path | None, Path | None, tuple[str, ...]]:
    """Inject private isolation flags for ``agy acp`` without modifying custom wrappers or user dirs.

    *omit* names injected flags to leave out after agy rejected them; only ``_DROPPABLE_FLAGS``
    count, the isolation flags are always injected. A user ``--sandbox=false`` or ``--agent X`` is
    replaced by ``--sandbox`` / the bridge agent (with a custom ``--gemini-dir``, where the bridge
    agent cannot be written, ``--agent`` is refused instead).

    Returns ``(effective_args, managed_app_data_dir, managed_cli_dir, workspace_dir, injected_flags)``
    where *injected_flags* are the keys (``agent``, ``sandbox``, ...) of the optional flags added here.
    """
    if not isolation_enabled() or not acp_args or acp_args[0] != "acp":
        return list(acp_args), None, None, None, ()
    omit = frozenset(omit) & _DROPPABLE_FLAGS
    effective = list(acp_args)
    injected: list[str] = []
    effective, sandbox_values = _pop_flag(effective, "sandbox", takes_value=False)
    if any(value is not None and value.strip().lower() not in _TRUE_FLAG_VALUES for value in sandbox_values):
        logger.warning("Antigravity ACP replaced a user --sandbox=<false> with --sandbox: Hermes isolation "
                       "keeps agy sandboxed (set HERMES_AGY_ACP_ISOLATE=0 to opt out).")
    user_set_gemini = _has_flag(effective, "--gemini-dir", "--gemini_dir")
    user_set_app = _has_flag(effective, "--app-data-dir", "--app_data_dir")
    user_set_cli = _has_flag(effective, "--cli_dir_name")
    managed_app: Path | None = None
    managed_cli: Path | None = None
    workspace_dir: Path | None = None
    if user_set_gemini:
        if any(arg.startswith("-") and arg != "--" and _flag_key(arg) == "agent" for arg in effective):
            # The bridge agent (tools: []) lives in the managed gemini dir, which a custom one replaces.
            raise RuntimeError(
                "Antigravity ACP isolation cannot honour a custom --agent together with a custom --gemini-dir: "
                "the Hermes bridge agent cannot be installed there. Remove --agent, or set "
                "HERMES_AGY_ACP_ISOLATE=0 to run agy unisolated on purpose.")
    else:
        gemini_dir, app_data_dir, cli_dir, workspace_dir = _prepare_isolated_dirs(cache_root)
        effective.extend(["--gemini-dir", str(gemini_dir)])
        if not user_set_app:
            effective.extend(["--app-data-dir", _MANAGED_APP_DATA_DIR])
            managed_app = app_data_dir
            if not user_set_cli:
                effective.extend(["--cli_dir_name", _MANAGED_CLI_DIR])
                managed_cli = cli_dir
        effective, agent_values = _pop_flag(effective, "agent", takes_value=True)
        if any(value != _MANAGED_AGENT_NAME for value in agent_values):
            logger.warning("Antigravity ACP replaced a user --agent with the %s bridge agent: Hermes isolation "
                           "runs agy without its native tools (set HERMES_AGY_ACP_ISOLATE=0 to opt out).",
                           agent)
        effective.extend(["--agent", agent])
        injected.append("agent")
    if "disable-telemetry" not in omit and not _has_flag(effective, "--disable-telemetry", "--disable_telemetry"):
        effective.append("--disable-telemetry")
        injected.append("disable-telemetry")
    effective.append("--sandbox")
    injected.append("sandbox")
    effective, custom_values = _pop_flag(effective, "include-default-customizations", takes_value=False)
    if any(value is not None and value.strip().lower() in _TRUE_FLAG_VALUES for value in custom_values):
        logger.warning("Antigravity ACP replaced a user --include-default-customizations=<true> with =false: "
                       "Hermes isolation keeps agy free of default customizations (set "
                       "HERMES_AGY_ACP_ISOLATE=0 to opt out).")
    effective.append("--include-default-customizations=false")
    injected.append("include-default-customizations")
    return effective, managed_app, managed_cli, workspace_dir, tuple(injected)


def _prune_logs(cli_dir: Path, keep: int = _LOG_KEEP_COUNT) -> None:
    """Keep only the newest *keep* regular ``acp-server-*.log`` files inside the managed CLI dir."""
    if os.path.islink(cli_dir):
        return
    log_dir = cli_dir / "log"
    if os.path.islink(log_dir) or not log_dir.is_dir():
        return
    dated: list[tuple[float, Path]] = []
    try:
        candidates = list(log_dir.glob("acp-server-*.log"))
    except OSError:
        return
    for entry in candidates:
        try:
            st = os.lstat(entry)
        except OSError:
            continue
        if stat.S_ISREG(st.st_mode):
            dated.append((st.st_mtime, entry))
    dated.sort(key=lambda item: item[0], reverse=True)
    for _, old in dated[max(keep, 0):]:
        with contextlib.suppress(OSError):
            if not os.path.islink(old):
                old.unlink()


def _read_varint(data: bytes, pos: int) -> tuple[int, int]:
    value, shift = 0, 0
    while pos < len(data):
        byte = data[pos]
        pos += 1
        value |= (byte & 0x7F) << shift
        if not (byte & 0x80):
            return value, pos
        shift += 7
        if shift > 63:
            raise ValueError("varint overflow")
    raise ValueError("truncated varint")


def _pb_entry_conversation_id(entry: bytes) -> str | None:
    """Extract field 1 (string conversation_id, last-field-wins) from one summary entry."""
    pos = 0
    cid: str | None = None
    while pos < len(entry):
        tag, pos = _read_varint(entry, pos)
        field_no, wire = tag >> 3, tag & 0x07
        if wire == 0:
            _, pos = _read_varint(entry, pos)
        elif wire == 1:
            pos += 8
        elif wire == 2:
            length, pos = _read_varint(entry, pos)
            end = pos + length
            if end > len(entry):
                raise ValueError("truncated length-delimited field")
            if field_no == 1:
                cid = entry[pos:end].decode("utf-8")
            pos = end
        elif wire == 5:
            pos += 4
        else:
            raise ValueError(f"unsupported wire type {wire}")
        if pos > len(entry):
            raise ValueError("field overran entry")
    return cid


def _strip_pb_summary_entry(pb_path: Path, session_id: str) -> bool:
    """Remove *session_id* from ``jetbox_summaries_proto.pb`` atomically; bail untouched on unknown schema."""
    with _PB_SUMMARY_LOCK:
        if os.path.islink(pb_path.parent) or os.path.islink(pb_path):
            return False
        data = _read_regular_file_bytes(pb_path, max_bytes=_MAX_PB_SUMMARY_BYTES)
        if data is None:
            return False
        pos = 0
        kept: list[bytes] = []
        removed = False
        try:
            while pos < len(data):
                start = pos
                tag, pos = _read_varint(data, pos)
                if tag != 0x0A:  # repeated field 1, length-delimited only
                    return False
                length, pos = _read_varint(data, pos)
                end = pos + length
                if end > len(data):
                    return False
                cid = _pb_entry_conversation_id(data[pos:end])
                if cid == session_id:
                    removed = True
                else:
                    kept.append(data[start:end])
                pos = end
        except (ValueError, UnicodeDecodeError):
            return False
        if not removed:
            return False
        fd, tmp_name = tempfile.mkstemp(dir=str(pb_path.parent), prefix=".tmp-pb-")
        try:
            with os.fdopen(fd, "wb") as fh:
                for chunk in kept:
                    fh.write(chunk)
            if not IS_WINDOWS:
                with contextlib.suppress(OSError):
                    os.chmod(tmp_name, 0o600)
            if os.path.islink(pb_path):
                with contextlib.suppress(OSError):
                    os.unlink(tmp_name)
                return False
            os.replace(tmp_name, pb_path)
            return True
        except OSError:
            with contextlib.suppress(OSError):
                os.unlink(tmp_name)
            return False


def _discard_conversation(app_data_dir: Path | None, session_id: str) -> None:
    """Delete one UUID-validated ACP session's artifacts from our managed isolated app data dir."""
    if _UUID_RE.match(str(session_id or "").strip().lower()):
        with contextlib.suppress(OSError):
            _session_note_path(str(session_id).strip().lower()).unlink(missing_ok=True)
    if app_data_dir is None or keep_history_enabled():
        return
    if os.path.islink(app_data_dir) or not app_data_dir.is_dir():
        return
    sid = str(session_id or "").strip().lower()
    if not _UUID_RE.match(sid):
        return
    conv_dir = app_data_dir / "conversations"
    if not os.path.islink(conv_dir) and conv_dir.is_dir():
        for db_file in conv_dir.glob(f"{sid}.db*"):
            with contextlib.suppress(OSError):
                if not os.path.islink(db_file):
                    db_file.unlink()
    brain_root = app_data_dir / "brain"
    brain_dir = brain_root / sid
    if not os.path.islink(brain_root) and not os.path.islink(brain_dir) and brain_dir.is_dir():
        shutil.rmtree(brain_dir, ignore_errors=True)
    annotations_dir = app_data_dir / "annotations"
    annotation = annotations_dir / f"{sid}.pbtxt"
    if not os.path.islink(annotations_dir) and not os.path.islink(annotation):
        with contextlib.suppress(OSError):
            annotation.unlink()
    summaries_db = app_data_dir / "conversation_summaries.db"
    try:
        db_stat = os.lstat(summaries_db)
    except OSError:
        db_stat = None
    if db_stat is not None and stat.S_ISREG(db_stat.st_mode):
        with _PB_SUMMARY_LOCK:
            try:
                with contextlib.closing(sqlite3.connect(str(summaries_db), timeout=1.0)) as conn:
                    conn.execute("DELETE FROM conversation_summaries WHERE conversation_id = ?", (sid,))
                    conn.commit()
            except sqlite3.Error as exc:
                logger.debug("Antigravity ACP summary DB cleanup skipped for %s: %s", sid, exc)
    _strip_pb_summary_entry(app_data_dir / "jetbox_summaries_proto.pb", sid)


# ── account usage and error classification ────────────────────────────────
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


def _cache_usage_snapshot(snapshot: Any, *, home: str | None = None) -> None:
    key = home or _real_home()
    with _LAST_USAGE_LOCK:
        _LAST_USAGE_CACHE[key] = (time.monotonic() + _USAGE_SNAPSHOT_TTL_SECONDS, snapshot)


def peek_cached_agy_usage() -> Any | None:
    """Return the last non-expired ``AccountUsageSnapshot`` for this home without running a subprocess."""
    key = _real_home()
    with _LAST_USAGE_LOCK:
        entry = _LAST_USAGE_CACHE.get(key)
        if entry is None:
            return None
        if time.monotonic() >= entry[0]:
            _LAST_USAGE_CACHE.pop(key, None)
            return None
        return entry[1]


def fetch_agy_usage(provider: str) -> Any | None:
    """On-demand plan windows from ``agy usage --json``; every failure is simply "unavailable"."""
    executable = resolve_agy_executable()
    if not executable:
        return None
    try:
        with _startup_turn():
            run = subprocess.run([executable, "usage", "--json"], env=child_env(), stdin=subprocess.DEVNULL,
                                 stdout=subprocess.PIPE, stderr=subprocess.DEVNULL,
                                 text=True, encoding="utf-8", errors="replace",
                                 timeout=_USAGE_FETCH_TIMEOUT_SECONDS,
                                 creationflags=hide_window_flags(), check=True)
        if len(run.stdout) > 512_000:
            return None
        payload = json.loads(run.stdout)
    except (OSError, subprocess.SubprocessError, ValueError, TypeError, RecursionError):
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

    snapshot = AccountUsageSnapshot(
        provider=provider, source="agy usage", title="Antigravity",
        fetched_at=datetime.now(timezone.utc), windows=tuple(windows),
        unavailable_reason=None if primary is not None else "Gemini weekly limit unavailable")
    _cache_usage_snapshot(snapshot)
    return snapshot


def _reset_at_for_model(snapshot: Any, model: str | None) -> float | None:
    if snapshot is None:
        return None
    now = time.time()
    windows = getattr(snapshot, "windows", ()) or ()
    want_claude = str(model or "").strip().lower().startswith("claude")
    resets: list[float] = []
    for window in windows:
        label = str(getattr(window, "label", "") or "").lower()
        if want_claude and "claude" not in label:
            continue
        if not want_claude and "gemini" not in label:
            continue
        reset_at = getattr(window, "reset_at", None)
        if reset_at is None:
            continue
        try:
            ts = float(reset_at.timestamp())
        except Exception:
            continue
        if ts <= now:
            continue
        used = getattr(window, "used_percent", None)
        if isinstance(used, (int, float)) and used >= 99.0:
            return ts
        resets.append(ts)
    return min(resets) if resets else None


def classify_agy_error(
    error: Exception, *, status_code: int | None = None, error_code: str | None = None,
    message: str = "", body: Any = None, model: str | None = None,
) -> dict[str, Any] | None:
    """Provider-scoped error classifier for ``agy-cli``."""
    text = (message or str(error or "")).lower()
    code_text = str(error_code or "").strip().lower()

    def _rate_limit(*, retryable: bool) -> dict[str, Any]:
        verdict: dict[str, Any] = {"reason": "rate_limit", "retryable": retryable, "should_fallback": True}
        reset_ts = _reset_at_for_model(peek_cached_agy_usage(), model)
        if reset_ts is not None and reset_ts > time.time():
            verdict["error_context"] = {"reset_at": reset_ts}
        return verdict

    if code_text == "non_retryable_quota_exceeded" or any(phrase in text for phrase in (
        "non_retryable_quota_exceeded", "third-party quota reached", "out of ai credits",
    )):
        return _rate_limit(retryable=False)
    if status_code == 429 or code_text in ("429", "resource_exhausted", "rate_limit_exceeded"):
        return _rate_limit(retryable=True)
    if not text:
        return None
    if any(phrase in text for phrase in (
        "request was cancelled", "cancelled before agy started", "cancelled while agy was starting",
    )):
        return {"reason": "unknown", "retryable": False, "should_fallback": False, "should_rotate_credential": False}
    if any(phrase in text for phrase in (
        "exceeds the maximum number of tokens", "input token count exceeds",
        "context length exceeded", "prompt is too long", "maximum context length",
    )):
        return {"reason": "context_overflow", "retryable": True, "should_compress": True, "should_fallback": False}
    if any(phrase in text for phrase in (
        "authentication required", "not logged into antigravity", "not signed in", "run `agy login`", "code=-32000",
    )):
        return {"reason": "auth", "retryable": False, "should_fallback": True}
    if (any(phrase in text for phrase in (
                "resource_exhausted", "resource exhausted", "quota exceeded",
                "quota reached", "quota limit reached", "model quota reached",
                "usage limit reached", "5-hour usage limit",
                "exhausted your capacity", "capacity exhausted", "model_capacity_exhausted",
                "rate limit", "too many requests",
            ))
            or re.search(r"\b(?:http|status|code|error)[\s:=]*429\b", text)):
        return _rate_limit(retryable=True)
    return None


def _send_cancel(proc: subprocess.Popen[str], session_id: str) -> None:
    """Ask agy to stop the reply in flight. The prompt then returns ``stopReason: cancelled`` and the
    session keeps the prompt it was answering (verified live against agy 1.6.1, also after a resume)."""
    message = {"jsonrpc": "2.0", "method": "session/cancel", "params": {"sessionId": session_id}}
    if proc.stdin is None:
        raise OSError("agy has no stdin")
    proc.stdin.write(json.dumps(message) + "\n")
    proc.stdin.flush()


def _send_session_close(
    proc: subprocess.Popen[str], session_id: str, *, request: Any = None, timeout: float = 1.5,
) -> None:
    """Send a best-effort ACP ``session/close`` and wait briefly for its reply before teardown."""
    if not session_id or proc.poll() is not None:
        return
    if callable(request):
        def _expire() -> None:
            with contextlib.suppress(Exception):
                kill_process_tree(proc)

        watchdog = threading.Timer(max(timeout, 0.1), _expire)
        watchdog.daemon = True
        watchdog.start()
        try:
            request("session/close", {"sessionId": session_id})
        except (RuntimeError, TimeoutError, OSError, ValueError):
            pass
        finally:
            watchdog.cancel()
            if threading.current_thread() is not watchdog:
                with contextlib.suppress(RuntimeError):
                    watchdog.join(timeout=2.0)
        return
    if proc.stdin is None:
        return
    try:
        proc.stdin.write(json.dumps({
            "jsonrpc": "2.0", "id": 999_999, "method": "session/close",
            "params": {"sessionId": session_id},
        }) + "\n")
        proc.stdin.flush()
    except (OSError, ValueError):
        pass


def _signing_in(proc: Any) -> bool:
    """Whether *proc* is an agy that started just now and has not answered ``session/new`` yet."""
    signed_in = getattr(proc, "agy_signed_in", None)
    return (isinstance(signed_in, threading.Event) and not signed_in.is_set() and proc.poll() is None
            and time.monotonic() - proc.agy_started < _SIGN_IN_SECONDS)


def _watch_sign_in(signed_in: threading.Event) -> Any:
    """Look at agy's output for the end of its sign-in: the first answer after the one to ``initialize``."""
    def look(line: str) -> None:
        if signed_in.is_set():
            return
        try:
            msg = json.loads(line)
        except ValueError:
            return
        if isinstance(msg, dict) and "id" in msg and "method" not in msg:
            answer = msg.get("result")
            if not (isinstance(answer, dict) and "protocolVersion" in answer):
                signed_in.set()
    return look


def kill_process_tree(proc: subprocess.Popen) -> None:
    """Stop *proc* and everything it started. agy launches helpers that outlive a plain terminate():
    on Windows ``taskkill /T`` walks the tree; on POSIX the child leads its own process group.

    An agy that is still signing in gets a moment to finish: it may be writing a renewed login to the
    OS keychain through a helper, and one killed at that point left the user signed out."""
    deadline = time.monotonic() + _SIGN_IN_GRACE_SECONDS
    while _signing_in(proc) and time.monotonic() < deadline:
        time.sleep(0.02)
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
    if proc.stdin is not None:
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            proc.stdin.close()


class _McpUnavailable(RuntimeError):
    """This agy cannot take Hermes' tools over MCP; the text bridge still works."""


class _AutoCloseStream:
    """Close a subprocess stdout/stderr pipe on the pump thread once EOF arrives. *look* sees each line first."""

    def __init__(self, stream: Any, look: Any = lambda line: None) -> None:
        self._stream = stream
        self._look = look

    def __iter__(self) -> Any:
        try:
            for line in self._stream:
                self._look(line)
                yield line
        except (OSError, ValueError, RuntimeError):
            pass
        finally:
            with contextlib.suppress(OSError, ValueError, RuntimeError):
                self._stream.close()

    def close(self) -> None:
        with contextlib.suppress(OSError, ValueError, RuntimeError):
            self._stream.close()

    def __getattr__(self, name: str) -> Any:
        return getattr(self._stream, name)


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
        self._explicit_acp_cwd = bool(kwargs.get("acp_cwd"))
        self._base_acp_cwd = ""
        super().__init__(*args, **kwargs)
        self._hermes_cwd = self._base_acp_cwd
        # Parked sessions by session scope, least recently parked first (dict order is the LRU order).
        self._parked: dict[str, _Continuation] = {}
        # Turns whose final prompt is waiting for its answer.
        self._answering: list[_Turn] = []
        self._unoffered_models: set[str] = set()
        self._mcp_refused = False  # this agy could not take the tools over MCP: do not try again
        self._fork_supported: bool | None = None

    @contextlib.contextmanager
    def _session(self, timeout_seconds: float, *, allow_file_requests: bool = False) -> Any:
        with self._own_session("", timeout_seconds, None, park=math.isinf(timeout_seconds),
                               allow_file_requests=allow_file_requests) as session:
            yield session

    @property
    def _idle(self) -> _Continuation | None:
        """The most recently parked session, or ``None`` (a lock-free view for logs and tests)."""
        return next(reversed(list(self._parked.values())), None)

    @property
    def _acp_cwd(self) -> str:
        turn = _TURN.get()
        if turn is not None and turn.spawn_cwd:
            return turn.spawn_cwd
        return self._base_acp_cwd

    @_acp_cwd.setter
    def _acp_cwd(self, value: str) -> None:
        self._base_acp_cwd = value

    def _spawn(self) -> subprocess.Popen[str]:
        turn = _TURN.get()
        if self._cancelled or (turn is not None and turn.stopped):
            raise RuntimeError("Antigravity ACP request was cancelled before agy started.")
        acp_args, stripped = sanitize_acp_args(self._acp_args)
        if stripped:
            logger.warning("%s removed %s from the ACP arguments: it auto-approves native agy "
                           "tools and would bypass Hermes approvals.", self.label, _FORBIDDEN_ACP_ARG)
        omit = turn.omitted_flags if turn is not None else frozenset()
        acp_args, managed_app, managed_cli, workspace_dir, injected_flags = _managed_acp_args(
            acp_args, omit=omit, agent=_MANAGED_MCP_AGENT_NAME if turn is not None and turn.tool_server is not None
            else _MANAGED_AGENT_NAME)
        if managed_cli is not None:
            _prune_logs(managed_cli)
        command = self._acp_command
        if os.sep not in command and not (os.altsep and os.altsep in command):
            command = resolve_agy_executable(command) or command
        isolated_ws = workspace_dir is not None and not self._explicit_acp_cwd
        spawn_cwd = str(workspace_dir) if isolated_ws else self._base_acp_cwd
        if turn is not None:
            turn.spawn_cwd = spawn_cwd
            turn.isolated_workspace = isolated_ws
        logger.info("%s spawning %s %s (cwd=%s)", self.label, command, " ".join(acp_args), spawn_cwd)
        spawn_started = time.perf_counter()
        try:
            proc = subprocess.Popen(
                [command, *acp_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                stderr=subprocess.PIPE, text=True, encoding="utf-8", errors="replace", bufsize=1,
                cwd=spawn_cwd, env=child_env(), creationflags=hide_window_flags(),
                start_new_session=not IS_WINDOWS,
            )
        except FileNotFoundError as exc:
            raise RuntimeError(f"Could not start {self.label} command '{self._acp_command}'. {self.missing_command_hint}") from exc
        if proc.stdin is None or proc.stdout is None:
            try:
                self._terminate_process(proc)
            finally:
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError, ValueError, RuntimeError):
                            pipe.close()
            raise RuntimeError(f"{self.label} process did not expose stdin/stdout pipes.")
        with self._active_process_lock:
            self._active_processes.add(proc)
            self.is_closed = False
            if turn is not None:
                turn.proc = proc
                turn.managed_app_data_dir = managed_app
                turn.injected_flags = injected_flags
            cancelled = self._cancelled or (turn is not None and turn.stopped)
        if cancelled:
            try:
                self._release_process(proc)
            finally:
                for pipe in (proc.stdin, proc.stdout, proc.stderr):
                    if pipe is not None:
                        with contextlib.suppress(OSError, ValueError, RuntimeError):
                            pipe.close()
            raise RuntimeError("Antigravity ACP request was cancelled while agy was starting.")
        signed_in = threading.Event()
        setattr(proc, "agy_started", time.monotonic())  # see _signing_in
        setattr(proc, "agy_signed_in", signed_in)
        setattr(proc, "stdout", _AutoCloseStream(proc.stdout, _watch_sign_in(signed_in)))
        if proc.stderr is not None:
            setattr(proc, "stderr", _AutoCloseStream(proc.stderr))
        if timing_enabled():
            logger.info("%s timing spawn=%.3fs", self.label, time.perf_counter() - spawn_started)
        return proc

    def _release_process(self, proc: subprocess.Popen[str]) -> None:
        """Reap one child without closing this reusable client (only ``close()`` marks it closed)."""
        with self._active_process_lock:
            self._active_processes.discard(proc)
        self._terminate_process(proc)

    def _terminate_process(self, proc: subprocess.Popen[str]) -> None:  # type: ignore[override]
        kill_process_tree(proc)

    def _handle_server_message(self, msg: dict[str, Any], **kwargs: Any) -> bool:
        """Note each native agy tool the model starts (a ``tool_call`` session update): Hermes never
        sees it, and agy spends an extra model call on it inside the round. Also keep the prompt's
        ``usage_update`` notifications, which tell those calls apart."""
        params = msg.get("params") if msg.get("method") == "session/update" else None
        update = params.get("update") if isinstance(params, dict) else None
        update = update if _PROMPTING.get() and isinstance(update, dict) else {}
        kind = str(update.get("sessionUpdate") or "").strip()
        turn = _TURN.get()
        if kind == "usage_update":
            used = _token_count(update.get("used"))
            if turn is not None:
                size = _token_count(update.get("size"))
                if size is not None and size >= 1024:
                    record_model_context_size(turn.model or str(turn.boundary.get("model") or "").strip(), size)
                if used:  # agy may open a turn with ``used: 0``
                    meta = update.get("_meta")
                    vendor = meta.get("antigravity") if isinstance(meta, dict) else None
                    usage = vendor.get("turnUsage") if isinstance(vendor, dict) else None
                    turn.usage_updates.append((used, usage if isinstance(usage, dict) else {}))
        elif kind in ("agent_message_chunk", "agent_thought_chunk"):
            message_id = update.get("messageId")
            if turn is not None and isinstance(message_id, str) and message_id.strip():
                turn.last_message_id = message_id.strip()
        elif kind == "tool_call" and turn is not None and self._take_misrouted_call(turn, params, update):
            return True
        elif kind == "tool_call" and not self._own_mcp_tool(update.get("name")):
            # The title is model-chosen text bound for a log line and the next prompt: plain chars only.
            name = str(update.get("title") or update.get("kind") or "unnamed")
            name = " ".join(re.sub(r"[^\w .:/-]", " ", name).split())[:80] or "unnamed"
            logger.warning("%s agy ran its native tool %r instead of a Hermes tool call; that costs an "
                           "extra model call.", self.label, name)
            if turn is not None:
                turn.native_tools.append(name)
        if turn is not None and turn.misrouted_calls and kind in (
                "agent_message_chunk", "agent_thought_chunk", "usage_update"):
            if not turn.misrouted_over:  # the model's next step, a reaction to agy's rejection: none of it counts
                turn.misrouted_over = True
                self._stop_after_calls(turn, turn.session_id)
            return True
        if turn is not None and turn.tool_server is not None:
            if msg.get("method") == "session/request_permission":
                self._answer_mcp_permission(turn.tool_server, msg, kwargs["process"])
                return True
            if kind in ("agent_message_chunk", "agent_thought_chunk") and turn.tool_server.called:
                return True  # only the model's reaction to the queued notes, cut off a moment later
        return super()._handle_server_message(msg, **kwargs)

    def _take_misrouted_call(self, turn: _Turn, params: dict[str, Any], update: dict[str, Any]) -> bool:
        """Take a call to an offered Hermes tool that the model made on agy's own function channel, and
        end the turn once no further call of the same step arrives.

        Only a call of this round's session that agy rejected as unknown, so nothing ran it. It may lack
        the nonce, which tells the model's calls from markup it quotes: nothing quoted can arrive as a
        function call. Another round's nonce marks a call that arrived late."""
        name, call_id, arguments = update.get("name"), update.get("toolCallId"), update.get("rawInput")
        arguments = {} if arguments is None else arguments  # a call without arguments
        if (turn.tool_server is not None or not turn.answering or turn.made_up_round
                or params.get("sessionId") != turn.session_id
                or not isinstance(name, str) or name not in turn.tools
                or not isinstance(call_id, str) or not isinstance(arguments, dict)
                or arguments.get(_NONCE_KEY, turn.nonce) != turn.nonce
                or update.get("status") != "failed"
                or not str(update.get("rawOutput") or "").startswith(f'unknown tool: "{name}"')):
            return False
        if call_id in turn.misrouted_calls:
            return True
        if turn.misrouted_over:
            logger.info("%s left out a later call to %r on agy's own function channel.", self.label, name)
            return True
        logger.info("%s took the call to %r from agy's own function channel, which does not know Hermes' tools.",
                    self.label, name)
        turn.misrouted_calls[call_id] = (name, {key: value for key, value in arguments.items() if key != _NONCE_KEY})
        if turn.misrouted_timer is not None:
            turn.misrouted_timer.cancel()
        turn.misrouted_timer = threading.Timer(
            _MISROUTED_QUIET_SECONDS, self._stop_after_calls, (turn, turn.session_id))
        turn.misrouted_timer.daemon = True
        turn.misrouted_timer.start()
        return True

    @staticmethod
    def _own_mcp_tool(name: Any) -> bool:
        turn = _TURN.get()
        return turn is not None and turn.tool_server is not None and turn.tool_server.offers(name)

    def _answer_mcp_permission(self, server: ToolServer, msg: dict[str, Any], process: subprocess.Popen[str]) -> None:
        """Allow, once, a call to one of our own MCP tools during a prompt: the call only queues it for
        Hermes, which applies its own approvals. Any other permission request is refused."""
        raw = msg.get("params")
        params: dict[str, Any] = raw if isinstance(raw, dict) else {}
        call, options = params.get("toolCall"), params.get("options")
        name = call.get("name") if isinstance(call, dict) else None
        allowed = _PROMPTING.get() and server.offers(name)
        wanted = "allow_once" if allowed else "reject_once"
        choice = next((option.get("optionId") for option in (options if isinstance(options, list) else [])
                       if isinstance(option, dict) and option.get("kind") == wanted), None)
        outcome = {"outcome": "cancelled"} if choice is None else {"outcome": "selected", "optionId": choice}
        if allowed:
            server.expect(str(name))
        self._send_message(process, {"jsonrpc": "2.0", "id": msg.get("id"), "result": {"outcome": outcome}})

    @staticmethod
    def _send_message(proc: subprocess.Popen[str], message: dict[str, Any]) -> None:
        if proc.stdin is None:
            return
        if _base_send_line is not None:
            _base_send_line(proc, proc.stdin, message)
        else:
            proc.stdin.write(json.dumps(message) + "\n")
            proc.stdin.flush()

    def _digest_parts(self, messages: Any, *, scope: str, model: Any, effort: str | None,
                      tools: Any, tool_choice: Any,
                      known_hashes: tuple[str, ...] = ()) -> tuple[bytes, tuple[str, ...], dict[str, str]]:
        """Digest of the reuse boundary as ``(digest, per-message hashes, per-setting hashes)``.

        The digest is chained from the per-setting hash and the sequence of per-message short
        hashes — never from a serialization of the whole transcript — so a round pays one
        per-message pass, not a full-payload dump plus a second pass to hash its parts. The
        first ``len(known_hashes)`` messages are not re-canonicalized: their hashes were
        computed earlier in this same round, over the same message objects (the parked-prefix
        check), and only the tail past them needs fresh work. Raises whatever the canonical
        dump raises; callers translate that to the empty digest."""
        items = list(messages or [])
        canonical_messages = []
        for message in items[len(known_hashes):]:
            if not isinstance(message, dict):
                raise TypeError("transcript message is not an object")
            canonical_messages.append(_canonical_message(message))
        context = {
            "scope": scope, "cwd": self._hermes_cwd, "isolated": isolation_enabled(),
            "model": str(model or ""), "effort": effort or "",
            "tools": tools or [], "tool_choice": tool_choice,
        }
        message_hashes = known_hashes + tuple(_short_hash(message) for message in canonical_messages)
        context_hashes = {key: _short_hash(value) for key, value in context.items()}
        chained = hashlib.sha256(_short_hash(context).encode("ascii"))
        for message_hash in message_hashes:
            chained.update(message_hash.encode("ascii"))
        return chained.digest(), message_hashes, context_hashes

    def _continuation_digest(self, messages: Any, *, scope: str, model: Any, effort: str | None,
                             tools: Any, tool_choice: Any, detail: dict[str, Any] | None = None,
                             known_hashes: tuple[str, ...] = ()) -> bytes:
        """Canonical digest of the reuse boundary; empty means unrepresentable, hence one-shot.

        With *detail*, also fills per-message and per-setting hashes so a later miss can name
        what changed."""
        try:
            digest, message_hashes, context_hashes = self._digest_parts(
                messages, scope=scope, model=model, effort=effort, tools=tools,
                tool_choice=tool_choice, known_hashes=known_hashes)
        except (TypeError, ValueError, RecursionError, UnicodeError):
            return b""
        if detail is not None:
            detail["messages"] = message_hashes
            detail["context"] = context_hashes
        return digest

    @staticmethod
    def _digest_difference(saved: _Continuation, detail: dict[str, Any], messages: list[dict[str, Any]]) -> str:
        context = detail.get("context")
        if not isinstance(context, dict):
            return "the transcript cannot be compared"
        changed = [key for key in _DIGEST_SETTINGS if saved.context_hashes.get(key) != context.get(key)]
        if changed:
            return " and ".join(changed) + " changed"
        for index, (old, new) in enumerate(zip(saved.message_hashes, detail.get("messages") or ())):
            if old != new:
                return f"transcript changed at message {index + 1} ({messages[index].get('role') or '?'})"
        return "transcript changed"

    @staticmethod
    def _close_channel(channel: _Continuation | None, *, graceful: bool = True,
                       keep_record: bool = False) -> None:
        if channel is None:
            return
        # keep_record leaves the parked record and agy's on-disk conversation in place, so the next
        # client (in a new Hermes process, or in this one) can resume the session. The session/close
        # above is harmless to that (verified live: a closed session still resumes); the local
        # discard is what would destroy it. A record naming another session is not this channel's:
        # then nothing would ever resume or clean this conversation, so it goes.
        keep = bool(keep_record and channel.scope
                    and (_read_parked_record(_parked_record_path(channel.scope)) or {}).get("session_id")
                    == channel.session_id)
        try:
            if graceful:
                with contextlib.suppress(Exception):
                    _send_session_close(channel.proc, channel.session_id, request=channel.request)
        finally:
            try:
                with contextlib.suppress(Exception):
                    channel.stack.close()
            finally:
                if keep:
                    _release_parked_record(channel.scope, channel.session_id)
                else:
                    _delete_parked_record(channel.scope, channel.session_id)
                    _discard_conversation(channel.app_data_dir, channel.session_id)

    def _close_turn_channel(self, turn: _Turn, *, graceful: bool = False) -> None:
        with self._active_process_lock:
            channel, turn.channel = turn.channel, None
        self._close_channel(channel, graceful=graceful)

    def _turn_stopped(self, turn: _Turn) -> bool:
        with self._active_process_lock:
            return turn.stopped or self._cancelled

    def _can_continue(self, turn: _Turn) -> bool:
        """Whether this turn's session may take one more prompt in the same request."""
        channel = turn.channel
        return bool(channel is not None and channel.proc.poll() is None and turn.ack_ok and turn.setup_ok
                    and not turn.timed_out and not self._turn_stopped(turn))

    @staticmethod
    def _stop_idle_timer(channel: _Continuation) -> threading.Timer | None:
        """Cancel *channel*'s idle timer; the caller holds the lock and joins the result outside it."""
        timer, channel.timer = channel.timer, None
        if timer is not None:
            timer.cancel()
        return timer

    @staticmethod
    def _join_timers(timers: list[threading.Timer | None]) -> None:
        for timer in timers:
            if timer is not None and timer is not threading.current_thread():
                with contextlib.suppress(RuntimeError):
                    timer.join()

    def _take_parked(self, scope: str) -> _Continuation | None:
        """Remove and return the session parked for *scope*; other scopes' sessions are untouched."""
        if not scope:
            return None
        with self._active_process_lock:
            channel = self._parked.pop(scope, None)
            timer = self._stop_idle_timer(channel) if channel is not None else None
        self._join_timers([timer])
        if channel is not None:
            # Back in use in this process: the cross-process record must not offer the
            # session to anyone else meanwhile. Parking again rewrites it.
            _delete_parked_record(scope, channel.session_id)
        return channel

    def _detach_all_parked(self) -> list[_Continuation]:
        with self._active_process_lock:
            channels = list(self._parked.values())
            self._parked.clear()
            timers = [self._stop_idle_timer(channel) for channel in channels]
        self._join_timers(timers)
        return channels

    def _continuation_tail(self, saved: _Continuation, messages: list[dict[str, Any]], turn: _Turn,
                           kwargs: dict[str, Any]) -> tuple[list[dict[str, Any]] | None, str]:
        """The new messages to send to the parked session, or ``None`` and why it cannot continue."""
        if not turn.scope:
            return None, "the request has no session scope"
        if not reuse_enabled():
            return None, "reuse is disabled"
        if not saved.digest:
            return None, "the parked session has no digest"
        # A channel rebuilt from a cross-process record has no process yet: it is only a
        # digest claim, verified by this same check before anything is spawned for it.
        if saved.proc is not None and saved.proc.poll() is not None:
            return None, "the parked agy child exited"
        if saved.context_hashes and saved.context_hashes.get("scope") != _short_hash(turn.scope):
            return None, "the parked session belongs to another conversation"
        if saved.count <= 0 or saved.count >= len(messages):
            return None, f"the transcript has {len(messages)} messages and the parked session covers {saved.count}"
        tail = messages[saved.count:]
        if saved.call_ids:
            tool_count = len(saved.call_ids)
            if len(tail) < tool_count:
                return None, "results are missing for the parked tool calls"
            tool_part, extra = tail[:tool_count], tail[tool_count:]
            ids = [str(message.get("tool_call_id") or "") for message in tool_part]
            if (any(str(message.get("role") or "") != "tool" or not call_id
                    for message, call_id in zip(tool_part, ids))
                    or len(set(ids)) != len(ids) or sorted(ids) != sorted(saved.call_ids)):
                return None, "the tool results do not answer the parked tool calls"
            if any(str(message.get("role") or "") != "user" for message in extra):
                return None, "a non-user message follows the parked tool results"
        else:
            rest = tail
            if saved.interrupted:
                # Hermes puts what it kept of the cut reply (or its own placeholder) before the new message.
                rest = list(itertools.dropwhile(
                    lambda message: message.get("role") == "assistant" and not message.get("tool_calls"), tail))
            if not rest or any(str(message.get("role") or "") != "user" for message in rest):
                return None, "a non-user message follows the parked reply"
        detail: dict[str, Any] = {}
        digest = self._continuation_digest(messages[:saved.count], scope=turn.scope, model=kwargs.get("model"),
                                           effort=turn.effort, tools=kwargs.get("tools"),
                                           tool_choice=kwargs.get("tool_choice"), detail=detail)
        # The digest is a chained hash of exactly these per-message and per-setting hashes,
        # so comparing them is the digest comparison — and it leaves the verified prefix
        # hashes on the turn for parking to reuse instead of hashing the prefix twice.
        if (not digest or tuple(detail.get("messages") or ()) != saved.message_hashes
                or detail.get("context") != saved.context_hashes):
            return None, self._digest_difference(saved, detail, messages)
        turn.prefix_hashes = tuple(detail.get("messages") or ())
        turn.prefix_count = saved.count
        turn.tail_roles = tuple(str(message.get("role") or "") for message in tail)
        return tail, ""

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
        """Park the turn's session under its scope, evicting the least recently parked session
        when the pool is full. Each parked session has its own idle timer."""
        channel = turn.channel
        if channel is None:
            return False
        scope = turn.scope
        parked = False
        displaced: list[tuple[_Continuation, str]] = []
        stopped_timers: list[threading.Timer | None] = []
        with self._active_process_lock:
            can_park = bool(scope and not turn.stopped and not self._cancelled and channel.proc.poll() is None
                            and channel.proc in self._active_processes)
            if can_park:
                replaced = self._parked.pop(scope, None)
                if replaced is not None and replaced is not channel:
                    stopped_timers.append(self._stop_idle_timer(replaced))
                    displaced.append((replaced, "a newer round of the same conversation parked"))
                while len(self._parked) >= _PARK_POOL_SIZE:
                    evicted = self._parked.pop(next(iter(self._parked)))
                    stopped_timers.append(self._stop_idle_timer(evicted))
                    displaced.append((evicted, f"least recently used; the pool holds {_PARK_POOL_SIZE}"))
                timer: threading.Timer

                def expire_idle() -> None:
                    with self._active_process_lock:
                        if self._parked.get(scope) is not channel or channel.timer is not timer:
                            return
                        del self._parked[scope]
                        channel.timer = None
                    logger.info("%s closing the parked agy session (idle for %.0f s; resumable from disk for %.0f s).",
                                self.label, idle_seconds(), retain_seconds())
                    self._close_channel(channel, keep_record=retain_seconds() > 0)

                timer = threading.Timer(idle_seconds(), expire_idle)
                timer.daemon = True
                channel.timer = timer
                channel.scope = scope
                self._parked[scope] = channel
                turn.channel = None
                parked = True
                timer.start()
        self._join_timers(stopped_timers)
        for old, why in displaced:
            logger.info("%s closing a parked agy session (%s).", self.label, why)
            self._close_channel(old, keep_record=old.scope != scope and retain_seconds() > 0)
        if not parked:
            turn.channel = None
            self._close_channel(channel, graceful=not self._turn_stopped(turn))
        elif reuse_enabled():
            # Offer the session to a later client (see _adopt_parked). A failed
            # record write only loses that chance; parking itself already succeeded.
            self._write_parked_record(channel)
        return parked

    # ── cross-process parking ────────────────────────────────────────────────

    def _spawn_key(self) -> str:
        """Identity of the agy universe a session lives in: the command, its (sanitized)
        arguments and the isolation switch. A parked record is only offered to a process
        whose spawn key matches — a session created under another ``--gemini-dir`` or with
        isolation off does not exist in this process's universe."""
        args, _stripped = sanitize_acp_args(self._acp_args)
        return _short_hash([str(self._acp_command or ""), list(args), isolation_enabled()])

    @staticmethod
    def _parse_fork_points(raw: Any) -> tuple[tuple[int, str], ...]:
        points: list[tuple[int, str]] = []
        if not isinstance(raw, (list, tuple)):
            return ()
        for entry in raw:
            if isinstance(entry, (list, tuple)) and len(entry) == 2:
                count, message_id = entry
                if isinstance(count, int) and not isinstance(count, bool) and count > 0 and isinstance(message_id, str) and message_id.strip():
                    points.append((count, message_id.strip()))
        return tuple(points[-_MAX_FORK_POINTS:])

    def _write_parked_record(self, channel: _Continuation) -> bool:
        if not channel.scope or not channel.session_id or not channel.digest:
            return False
        record = {
            "version": _PARKED_RECORD_VERSION,
            "scope": channel.scope,
            "session_id": channel.session_id,
            "spawn_key": self._spawn_key(),
            "pid": os.getpid(),
            "process": _process_id(),
            "parked_at": time.time(),
            "count": channel.count,
            "digest": channel.digest.hex(),
            "message_hashes": list(channel.message_hashes),
            "context_hashes": dict(channel.context_hashes),
            "call_ids": list(channel.call_ids),
            "nonces": sorted(channel.nonces),
            "notice": channel.notice,
            "thought_levels": list(channel.thought_levels),
            "thought_level": channel.thought_level,
            "interrupted": channel.interrupted,
            "mcp": channel.tool_server is not None,
            "fork_points": [[c, mid] for c, mid in channel.fork_points],
            "app_data_dir": str(channel.app_data_dir) if channel.app_data_dir is not None else None,
        }
        path = _parked_record_path(channel.scope)
        previous = _read_parked_record(path)
        try:
            _write_private_json(path, record)
        except (OSError, ValueError) as exc:
            logger.debug("%s could not write the cross-process parked record: %s", self.label, exc)
            return False
        if (previous is not None and previous.get("session_id") != channel.session_id
                and not _record_holder_alive(previous)):
            # The only pointer to that conversation is gone; a live holder cleans up its own.
            _discard_conversation(_record_app_dir(previous), str(previous.get("session_id") or ""))
        self._sweep_parked_records()
        return True

    def _sweep_parked_records(self) -> None:
        """Drop expired records no live client holds, and their conversations. Then drop the
        conversations a dead Hermes process left without a record (see ``_note_session``)."""
        try:
            _restore_stranded_claims()
            paths = list(_parked_records_dir().glob("*.json"))
        except OSError:
            return
        now = time.time()
        for path in paths:
            record = _read_parked_record(path)
            if record is None:
                continue
            try:
                expired = now - float(record.get("parked_at") or 0) > _record_ttl()
            except (TypeError, ValueError):
                continue
            if not expired or _record_holder_alive(record):
                continue
            # Claim before deleting: another thread may park this scope again between the read
            # above and here, and its fresh record must survive.
            claimed = _claim_path(path, "sweep")
            if claimed is None:
                continue
            try:
                if _read_parked_record(claimed) != record:
                    with contextlib.suppress(OSError):
                        if not path.exists():
                            os.replace(claimed, path)
                    continue
                _discard_conversation(_record_app_dir(record), str(record.get("session_id") or ""))
            finally:
                with contextlib.suppress(OSError):
                    claimed.unlink(missing_ok=True)
        self._sweep_orphan_sessions()

    @staticmethod
    def _sweep_orphan_sessions() -> None:
        if keep_history_enabled():
            return
        try:
            notes = list((_hermes_cache_root() / "sessions").glob("*.json"))
        except OSError:
            return
        orphans = []
        for path in notes:
            note = _read_parked_record(path)
            try:
                age = time.time() - float((note or {}).get("started_at") or 0)
            except (TypeError, ValueError):
                continue
            if note is not None and age > _ORPHAN_GRACE_SECONDS and not _record_holder_alive(note):
                orphans.append((path, note))
        if not orphans:
            return
        named = {(_read_parked_record(path) or {}).get("session_id") for path in _parked_records_dir().glob("*.json*")}
        for path, note in orphans:
            session_id = str(note.get("session_id") or "")
            # Read again: a client resuming the session now has just put its own pid there.
            if session_id not in named and _read_parked_record(path) == note:
                _discard_conversation(_record_app_dir(note), session_id)

    def _adopt_parked(self, turn: _Turn, full_messages: list[dict[str, Any]],
                      kwargs: dict[str, Any]) -> tuple[_Continuation, list[dict[str, Any]]] | None:
        """Claim the parked record for *turn*'s scope and resume its session, whose agy child is gone.

        Returns ``(channel, tail)`` exactly like an in-process reuse hit, or ``None`` —
        the turn untouched — whenever the record, the transcript or the resumed session
        does not check out. Adoption never fails the turn: the caller falls back to a
        fresh session and the full transcript."""
        scope = turn.scope
        path = _parked_record_path(scope)
        claimed = _claim_path(path, "claim")
        if claimed is None:
            return None
        started = time.perf_counter()
        try:
            record = _read_parked_record(claimed)
            if record is None:
                turn.adopt_miss = "its record is unreadable"
                return None  # corrupt: unusable for anyone, and the claim already removed it
            record_app_dir = _record_app_dir(record)
            session_id = str(record.get("session_id") or "").strip()

            def restore() -> None:
                # Not ours to consume (another configuration or version, or a live client
                # still holds the session in memory): put the record back.
                with contextlib.suppress(OSError):
                    if not path.exists():
                        os.replace(claimed, path)

            if (record.get("version") != _PARKED_RECORD_VERSION or record.get("scope") != scope
                    or record.get("spawn_key") != self._spawn_key() or not session_id):
                turn.adopt_miss = "it was parked under another agy command, isolation setting or plugin version"
                restore()
                return None
            mcp = record.get("mcp") is True  # the session goes on the way it began
            if mcp and not self._offers_mcp_tools(turn):
                turn.adopt_miss = "Hermes' tools no longer go over MCP, as they did when it was parked"
                restore()
                return None
            if _record_holder_alive(record):
                turn.adopt_miss = f"process {record.get('pid')} still holds it"
                restore()
                return None
            try:
                parked_at = float(record.get("parked_at") or 0)
                count = int(record.get("count") or 0)
                digest = bytes.fromhex(str(record.get("digest") or ""))
                message_hashes = tuple(str(item) for item in record.get("message_hashes") or ())
                context_hashes = {str(key): str(value)
                                   for key, value in (record.get("context_hashes") or {}).items()}
                call_ids = tuple(str(item) for item in record.get("call_ids") or ())
                nonces = frozenset(str(item) for item in record.get("nonces") or ())
                thought_levels = tuple(str(item) for item in record.get("thought_levels") or ())
                thought_level = str(record.get("thought_level") or "")
            except (AttributeError, TypeError, ValueError):
                turn.adopt_miss = "its record is unreadable"
                _discard_conversation(record_app_dir, session_id)
                return None
            age = time.time() - parked_at
            if age > _record_ttl():
                turn.adopt_miss = f"it was parked {age:.0f} s ago and expired"
                _discard_conversation(record_app_dir, session_id)
                return None
            if not digest or count <= 0 or len(message_hashes) != count:
                turn.adopt_miss = "its record is incomplete"
                _discard_conversation(record_app_dir, session_id)
                return None
            fork_points = self._parse_fork_points(record.get("fork_points"))
            detached = _Continuation(
                stack=contextlib.ExitStack(), session={}, request=None,
                proc=None,  # type: ignore[arg-type]  # a digest claim only; loaded below on a match
                session_id=session_id, app_data_dir=record_app_dir, count=count, digest=digest,
                call_ids=call_ids, message_hashes=message_hashes, context_hashes=context_hashes,
                notice=str(record.get("notice") or ""), nonces=nonces, scope=scope,
                thought_levels=thought_levels, thought_level=thought_level,
                interrupted=record.get("interrupted") is True, fork_points=fork_points)
            tail, miss = self._continuation_tail(detached, full_messages, turn, kwargs)
            if tail is None:
                turn.adopt_miss = f"it cannot continue: {miss}"
                if detached.fork_points:
                    turn.missed_adopted = (detached, mcp)
                else:
                    _discard_conversation(record_app_dir, session_id)
                return None
            budget = _timeout_seconds(kwargs.get("timeout"))
            stack = contextlib.ExitStack()
            token = _TURN.set(turn)
            # Ours from here on, for a sweep of another process that looks at its note right now.
            _note_session(record_app_dir, session_id)
            try:
                session, request = self._enter_loaded_session(
                    stack, budget if budget is not None else 120.0, session_id=session_id, turn=turn, mcp=mcp)
            except Exception as exc:
                turn.adopt_miss = f"agy could not resume it: {exc}"
                turn.tool_server = None
                stack.close()
                _discard_conversation(record_app_dir, session_id)
                return None
            finally:
                _TURN.reset(token)
            channel = _Continuation(
                stack=stack, session=session, request=request, proc=turn.proc,
                session_id=session_id, app_data_dir=turn.managed_app_data_dir, count=count,
                digest=digest, call_ids=call_ids, message_hashes=message_hashes,
                context_hashes=context_hashes, notice=detached.notice, nonces=nonces, scope=scope,
                thought_levels=thought_levels, thought_level=thought_level, tool_server=turn.tool_server,
                agent_capabilities=dict(turn.agent_capabilities), fork_points=fork_points)
            turn.adopted = True
            if timing_enabled():
                logger.info("%s timing adopt=%.3fs", self.label,
                            time.perf_counter() - started)
            logger.info("%s resumed the agy session parked for this conversation %.0f s ago%s.", self.label, age,
                        ", after an interrupted reply" if detached.interrupted else "")
            return channel, tail
        finally:
            with contextlib.suppress(OSError):
                claimed.unlink(missing_ok=True)

    def _enter_with_flag_retry(self, stack: contextlib.ExitStack, timeout_seconds: float, *,
                               turn: _Turn | None, make_context: Any) -> tuple[dict[str, Any], Any]:
        """Enter an ACP session context, retrying without the one injected flag agy named as
        unsupported — only that flag, only when Hermes injected it and it is droppable."""
        started = time.monotonic()

        def stopped() -> bool:
            return self._cancelled or (turn is not None and turn.stopped)

        while True:
            try:
                with _startup_turn(stopped):
                    remaining = timeout_seconds - (time.monotonic() - started)
                    session, request = stack.enter_context(make_context(remaining))
                if turn is not None:
                    _note_session(turn.managed_app_data_dir, str(session.get("sessionId") or "").strip())
                if stopped():  # the process was left to finish signing in; nothing else may run on it
                    raise RuntimeError("Antigravity ACP request was cancelled while agy was starting.")
                return session, request
            except RuntimeError as exc:
                if stopped():
                    raise
                if turn is None or not turn.injected_flags:
                    raise
                message = str(exc or "")
                if not _UNSUPPORTED_FLAG_RE.search(message):
                    raise
                # Retry only without the one injected flag agy named, and only if it is droppable.
                # An unnamed flag, an isolation flag or a flag Hermes did not add fails the request.
                flag = _rejected_flag(message)
                if (flag is None or flag not in _DROPPABLE_FLAGS or flag not in turn.injected_flags
                        or flag in turn.omitted_flags):
                    named = f"--{flag}" if flag else "a startup flag it did not name"
                    raise RuntimeError(
                        f"{self.label} rejected {named} at startup, so the request was stopped instead of "
                        "running agy without Hermes isolation (--agent, --sandbox, "
                        "--include-default-customizations=false). Update agy, or set HERMES_AGY_ACP_ISOLATE=0 "
                        f"to run it unisolated on purpose. agy said: {message}") from exc
                if time.monotonic() - started >= timeout_seconds:
                    raise
                logger.warning("%s agy rejected --%s at startup (%s); retrying without that flag only.",
                               self.label, flag, exc)
                turn.omitted_flags = turn.omitted_flags | {flag}
                turn.injected_flags = ()
                turn.proc = None

    def _enter_loaded_session(self, stack: contextlib.ExitStack, timeout_seconds: float, *,
                              session_id: str, turn: _Turn | None = None,
                              mcp: bool = False) -> tuple[dict[str, Any], Any]:
        """``_enter_session`` for a parked session: ``session/resume`` or ``session/load``, not ``session/new``."""
        if turn is not None and mcp:
            turn.tool_server = stack.enter_context(ToolServer(turn.tool_schemas))
        return self._enter_with_flag_retry(
            stack, timeout_seconds, turn=turn,
            make_context=lambda remaining: self._own_session(session_id, remaining, turn.tool_server if turn else None))

    def _enter_forked_session(self, stack: contextlib.ExitStack, timeout_seconds: float, *,
                              source_session_id: str, fork_message_id: str = "", turn: _Turn | None = None,
                              mcp: bool = False) -> tuple[dict[str, Any], Any]:
        """``_enter_session`` via ACP ``session/fork`` from an existing session (optionally at *fork_message_id*)."""
        if turn is not None and mcp:
            turn.tool_server = stack.enter_context(ToolServer(turn.tool_schemas))
        return self._enter_with_flag_retry(
            stack, timeout_seconds, turn=turn,
            make_context=lambda remaining: self._own_session(
                "", remaining, turn.tool_server if turn else None,
                fork_from=source_session_id, fork_message_id=fork_message_id))

    @contextlib.contextmanager
    def _own_session(self, session_id: str, timeout_seconds: float, tool_server: ToolServer | None = None,
                     *, park: bool = True, fork_from: str = "", fork_message_id: str = "",
                     allow_file_requests: bool = False) -> Any:
        """Start one ACP process and yield the base ``_session`` shape for what that one cannot do:
        resume *session_id*, fork *fork_from*, or start a session that takes Hermes' tools from
        *tool_server* / captures capabilities for multimodal prompts. The setup is bounded by
        *timeout_seconds*; with *park* the deadline then opens up and the caller's per-round timer
        governs prompts, like a base session entered for parking."""
        proc = self._spawn()
        inbox: queue.Queue[dict[str, Any]] = queue.Queue()
        stderr_tail: deque[str] = deque(maxlen=40)

        def _decode(line: str) -> dict[str, Any]:
            try:
                return json.loads(line)
            except Exception:
                return {"raw": line.rstrip("\n")}

        def _pump(stream: Any, sink: Any) -> None:
            for line in stream or ():
                sink(line)

        stdout_pump = threading.Thread(
            target=_pump, args=(proc.stdout, lambda line: inbox.put(_decode(line))), daemon=True)
        stdout_pump.start()
        stderr_pump = threading.Thread(
            target=_pump, args=(proc.stderr, lambda line: stderr_tail.append(line.rstrip("\n"))),
            daemon=True)
        stderr_pump.start()
        request_ids = iter(range(1, 1 << 62))
        deadline = [time.monotonic() + timeout_seconds]

        def _request(method: str, params: dict[str, Any], *, text_parts: list[str] | None = None,
                     reasoning_parts: list[str] | None = None) -> Any:
            request_id = next(request_ids)
            message = {"jsonrpc": "2.0", "id": request_id, "method": method, "params": params}
            self._send_message(proc, message)
            exit_deadline = None
            while time.monotonic() < min(deadline[0], exit_deadline or deadline[0]):
                if exit_deadline is None and proc.poll() is not None:
                    exit_deadline = time.monotonic() + 1.0
                try:
                    msg = inbox.get(timeout=0.1)
                except queue.Empty:
                    if exit_deadline is not None and not stdout_pump.is_alive() and inbox.empty():
                        break
                    continue
                if self._handle_server_message(
                    msg, process=proc, cwd=self._acp_cwd, text_parts=text_parts,
                    reasoning_parts=reasoning_parts, allow_file_requests=allow_file_requests,
                ) or msg.get("id") != request_id:
                    continue
                if "error" in msg:
                    raise RuntimeError(self._request_error(method, msg.get("error") or {}))
                return msg.get("result")
            if proc.poll() is not None:
                stderr_pump.join(timeout=1.0)
                stderr_text = "\n".join(stderr_tail).strip()
                if (vendor_error := self.early_exit_error(stderr_text)) is not None:
                    raise RuntimeError(vendor_error)
                raise RuntimeError(f"{self.label} process exited early: {stderr_text or f'exit code {proc.returncode}'}")
            raise TimeoutError(f"Timed out waiting for {self.label} response to {method}.")

        try:
            init = _request("initialize", _BASE_INITIALIZE_PARAMS) or {}
            capabilities = init.get("agentCapabilities") if isinstance(init, dict) else None
            capabilities = capabilities if isinstance(capabilities, dict) else {}
            session_caps = capabilities.get("sessionCapabilities")
            self._fork_supported = isinstance(session_caps, dict) and session_caps.get("fork") is not None
            if (turn := _TURN.get()) is not None:
                turn.agent_capabilities = dict(capabilities)
            params: dict[str, Any] = {"cwd": self._acp_cwd, "mcpServers": []}
            unavailable = ""
            if tool_server is not None:
                offered = capabilities.get("mcpCapabilities")
                if isinstance(offered, dict) and offered.get("http"):
                    # Eager: the tools are offered under their own names, not behind a generic call_mcp_tool.
                    params.update(mcpServers=[tool_server.spec()],
                                  _meta={"antigravity": {"eagerMcpServers": ["hermes"]}})
                else:
                    unavailable = "does not take MCP servers over HTTP"
            if fork_from:
                session = self._fork_session(
                    _request, capabilities, params, fork_from=fork_from, fork_message_id=fork_message_id)
            elif session_id:
                session = self._resume_session(_request, capabilities, {"sessionId": session_id, **params})
            else:
                session = _request("session/new", params) or {}
                if not str(session.get("sessionId") or "").strip():
                    raise RuntimeError(f"{self.label} did not return a sessionId.")
            if tool_server is not None and not unavailable and not tool_server.listed.wait(_MCP_CONNECT_SECONDS):
                unavailable = "did not connect to Hermes' tool server"
            if unavailable:  # said only now: an agy that has answered above is signed in and can be stopped
                if (turn := _TURN.get()) is not None:
                    _note_session(turn.managed_app_data_dir, str(session.get("sessionId") or "").strip())
                raise _McpUnavailable(f"{self.label} {unavailable}.")
            if park:
                deadline[0] = math.inf
            yield session, _request
        finally:
            self._release_process(proc)

    def _fork_session(self, request: Any, capabilities: dict[str, Any], params: dict[str, Any],
                      *, fork_from: str, fork_message_id: str = "") -> dict[str, Any]:
        """Fork *fork_from* via ACP ``session/fork`` (optionally at *fork_message_id* via JetBrains AIR meta)."""
        session_caps = capabilities.get("sessionCapabilities")
        if not isinstance(session_caps, dict) or session_caps.get("fork") is None:
            raise RuntimeError(f"{self.label} does not advertise ACP session/fork.")
        fork_params: dict[str, Any] = {"sessionId": fork_from, **params}
        if fork_message_id:
            meta = dict(fork_params.get("_meta")) if isinstance(fork_params.get("_meta"), dict) else {}
            meta["jetbrains"] = {"air": {"fork": {"version": 1, "messageId": fork_message_id}}}
            fork_params["_meta"] = meta
        session = request("session/fork", fork_params) or {}
        if not isinstance(session, dict):
            raise RuntimeError(f"{self.label} did not return a valid session/fork response.")
        new_sid = str(session.get("sessionId") or "").strip()
        if not new_sid or new_sid == fork_from:
            raise RuntimeError(f"{self.label} did not return a new sessionId for session/fork.")
        return {**session, "sessionId": new_sid}

    def _resume_session(self, request: Any, capabilities: dict[str, Any], params: dict[str, Any]) -> dict[str, Any]:
        """Resume ``params["sessionId"]``: with ``session/resume`` when agy offers it, which skips the
        replay of the whole conversation that ``session/load`` sends, else (or if it fails) with the latter."""
        session_caps = capabilities.get("sessionCapabilities")
        methods = ["session/resume"] if isinstance(session_caps, dict) and session_caps.get("resume") is not None else []
        if capabilities.get("loadSession") is not False:
            methods.append("session/load")
        if not methods:
            raise RuntimeError(f"{self.label} advertises neither ACP session/resume nor session/load.")
        try:
            session = request(methods[0], params)
        except RuntimeError as exc:
            if len(methods) == 1:
                raise
            logger.info("%s %s failed (%s); trying %s.", self.label, methods[0], exc, methods[1])
            session = request(methods[1], params)
        session = session if isinstance(session, dict) else {}
        # The protocol lets the answer leave the id out; one that names another session is wrong.
        if str(session.get("sessionId") or params["sessionId"]).strip() != params["sessionId"]:
            raise RuntimeError(f"{self.label} did not resume session {params['sessionId']}.")
        return {**session, "sessionId": params["sessionId"]}

    # ── interrupts ───────────────────────────────────────────────────────────

    def _begin_answer(self, turn: _Turn) -> None:
        with self._active_process_lock:
            if turn.stopped or self._cancelled:
                raise RuntimeError("Antigravity ACP request was cancelled.")
            turn.answering = True
            self._answering.append(turn)

    def _end_answer(self, turn: _Turn) -> None:
        with self._active_process_lock:
            turn.answering = False
            self._answering = [other for other in self._answering if other is not turn]

    def _interrupt_turn(self, turn: _Turn) -> bool:
        """Stop the reply *turn* waits for with ``session/cancel`` instead of killing agy, so the next
        round continues the session: ``_run_prompt`` sees the prompt return and hands it over. False
        when no reply is in flight or its session could not be continued; the caller then kills it."""
        with self._active_process_lock:
            if turn.interrupted:
                return True
            channel = turn.channel
            if (not turn.answering or channel is None or not turn.scope or not reuse_enabled() or turn.timed_out
                    or not turn.ack_ok or not turn.setup_ok or channel.proc.poll() is not None):
                return False
            turn.interrupted = True
            _HAND_OVERS[turn.scope] = threading.Event()
        watchdog = threading.Timer(_CANCEL_GRACE_SECONDS, lambda: turn.answering and kill_process_tree(channel.proc))
        watchdog.daemon = True
        watchdog.start()
        try:
            _send_cancel(channel.proc, channel.session_id)
        except (OSError, ValueError):
            kill_process_tree(channel.proc)
        return True

    def _hand_over(self, turn: _Turn) -> None:
        """Leave an interrupted reply's session on disk for the next round, which may run on another
        client: Hermes drops the one it cancelled. The record ends before the cut reply."""
        with self._active_process_lock:
            channel, turn.channel = turn.channel, None
        if channel is None:
            return
        detail: dict[str, Any] = {}
        messages = turn.boundary.get("messages") or []
        digest = self._continuation_digest(**turn.boundary, scope=turn.scope, effort=turn.effort, detail=detail,
                                           known_hashes=self._known_hashes(turn, messages))
        channel.scope, channel.count, channel.digest, channel.call_ids = turn.scope, len(messages), digest, ()
        channel.message_hashes = tuple(detail.get("messages") or ())
        channel.context_hashes = dict(detail.get("context") or {})
        channel.interrupted = True
        channel.notice = " ".join([_INTERRUPTED_NOTICE, *([_native_tools_notice(
            turn.native_tools, mcp=turn.tool_server is not None)] if turn.native_tools else [])])
        if turn.nonce:
            channel.nonces = channel.nonces | {turn.nonce}
        # This round took the conversation's record when it began: one there now is a newer round's.
        kept = (not turn.made_up_round and not _parked_record_path(turn.scope).exists()
                and self._write_parked_record(channel))
        logger.info("%s reply interrupted; %s.", self.label,
                    "the next round resumes its agy session" if kept else "its agy session is not kept")
        self._close_channel(channel, keep_record=kept)

    @staticmethod
    def _known_hashes(turn: _Turn, messages: list[Any]) -> tuple[str, ...]:
        """The parked prefix's hashes this round already verified, when they cover part of *messages*."""
        known = turn.prefix_hashes
        return known if known and len(known) == turn.prefix_count <= len(messages) else ()

    def cancel(self) -> None:
        """Latch cancelled and stop the turn's processes. A reply in flight is stopped with
        ``session/cancel`` and its session kept for the next round (see :meth:`_interrupt_turn`);
        everything else is killed.

        Verified against Hermes main (agent/client_lifecycle.py): the only caller of a
        provider client's ``cancel()`` is the cross-thread abort path, which poisons the
        request slot so the pool never reuses that client — a permanent latch matches that
        lifecycle. ``close()`` still clears it, so a client Hermes closes and unexpectedly
        reuses starts fresh instead of failing every later request as "cancelled".
        """
        with self._active_process_lock:
            self._cancelled = True
            procs = tuple(self._active_processes)
            answering = list(self._answering)
            parked = list(self._parked.values())
            self._parked.clear()
            for channel in parked:
                self._stop_idle_timer(channel)
        spared = {id(turn.proc) for turn in answering if self._interrupt_turn(turn)}
        spared.update(id(channel.proc) for channel in parked)
        for proc in procs:
            if id(proc) in spared:
                continue
            if _signing_in(proc):  # do not hold up the interrupt while agy finishes that
                threading.Thread(target=self._terminate_process, args=(proc,), daemon=True).start()
            else:
                self._terminate_process(proc)
        for channel in parked:  # last: each may take a moment to stop
            logger.info("%s closing the parked agy session (client cancelled).", self.label)
            self._close_channel(channel, graceful=False, keep_record=True)

    def close(self) -> None:
        for channel in self._detach_all_parked():
            logger.info("%s closing the parked agy session (client closed).", self.label)
            self._close_channel(channel, keep_record=True)
        super().close()
        # Catch any concurrent turn that parked before super().close() cleared active processes.
        for channel in self._detach_all_parked():
            self._close_channel(channel, keep_record=True)
        with self._active_process_lock:
            self._cancelled = False

    def _runs_isolated(self) -> bool:
        """Whether the managed agent and its empty MCP configuration apply (see ``_managed_acp_args``):
        only then can no other server pass for ours."""
        args = self._acp_args
        return bool(isolation_enabled() and args and args[0] == "acp" and not _has_flag(args, "--gemini-dir", "--gemini_dir"))

    def _offers_mcp_tools(self, turn: _Turn) -> bool:
        if not turn.tools or not mcp_tools_enabled() or self._mcp_refused or not self._runs_isolated():
            return False
        if _tools_fit_mcp(turn.tool_schemas):
            return True
        logger.info("%s Hermes' %d tools exceed what agy takes over MCP; they stay on the text bridge.",
                    self.label, len(turn.tool_schemas))
        return False

    def _stop_after_calls(self, turn: _Turn, session_id: str) -> None:
        """The model has made its tool calls: end the turn before it reacts to the queued notes (MCP) or
        makes up their results (text)."""
        with self._active_process_lock:
            proc = turn.proc if turn.answering and not turn.interrupted else None
        if proc is not None:
            with contextlib.suppress(OSError, ValueError):
                _send_cancel(proc, session_id)

    def _fork_candidate_tail(
        self, source: _Continuation, messages: list[dict[str, Any]], turn: _Turn,
        kwargs: dict[str, Any], *, same_scope: bool, source_mcp: bool, want_mcp: bool,
    ) -> tuple[list[dict[str, Any]], int, str, tuple[str, ...]] | None:
        """Best matching fork point in *source* for *messages*, or ``None``."""
        if (not reuse_enabled() or not source.session_id or not source.message_hashes
                or not source.context_hashes or source_mcp != want_mcp):
            return None
        current_context = {
            "cwd": self._hermes_cwd, "isolated": isolation_enabled(),
            "model": str(kwargs.get("model") or ""), "effort": turn.effort or "",
            "tools": kwargs.get("tools") or [], "tool_choice": kwargs.get("tool_choice"),
        }
        try:
            for key, value in current_context.items():
                if source.context_hashes.get(key) != _short_hash(value):
                    return None
        except (TypeError, ValueError, RecursionError, UnicodeError):
            return None
        candidates: list[tuple[int, str]] = []
        if not same_scope and not source.call_ids and not source.interrupted and 0 < source.count < len(messages):
            candidates.append((source.count, ""))
        seen_counts = {count for count, _ in candidates}
        for fp_count, fp_msg_id in source.fork_points:
            if fp_msg_id and 0 < fp_count < len(messages) and fp_count not in seen_counts:
                candidates.append((fp_count, fp_msg_id))
                seen_counts.add(fp_count)
        candidates.sort(key=lambda item: item[0], reverse=True)
        for fp_count, fp_msg_id in candidates:
            if fp_count > len(source.message_hashes):
                continue
            tail = messages[fp_count:]
            if not tail or any(str(message.get("role") or "") != "user" for message in tail):
                continue
            detail: dict[str, Any] = {}
            digest = self._continuation_digest(
                messages[:fp_count], scope=source.scope or turn.scope, model=kwargs.get("model"),
                effort=turn.effort, tools=kwargs.get("tools"), tool_choice=kwargs.get("tool_choice"),
                detail=detail)
            msg_hashes = tuple(detail.get("messages") or ())
            if digest and msg_hashes == source.message_hashes[:fp_count]:
                return tail, fp_count, fp_msg_id, msg_hashes
        return None

    def _try_fork_parked(
        self, turn: _Turn, full_messages: list[dict[str, Any]], kwargs: dict[str, Any],
        *, same_scope_saved: _Continuation | None = None, same_scope_mcp: bool | None = None,
    ) -> tuple[_Continuation, list[dict[str, Any]]] | None:
        """Try to fork a live or on-disk parked session without modifying or deleting the source."""
        if self._fork_supported is False:
            return None
        want_mcp = self._offers_mcp_tools(turn)
        candidates: list[tuple[_Continuation, bool, bool]] = []
        seen_sids: set[str] = set()
        if same_scope_saved is not None and same_scope_saved.session_id:
            source_mcp = same_scope_saved.tool_server is not None if same_scope_mcp is None else same_scope_mcp
            candidates.append((same_scope_saved, True, source_mcp))
            seen_sids.add(same_scope_saved.session_id)
        with self._active_process_lock:
            other_live = list(self._parked.values())
        for channel in other_live:
            if channel.session_id and channel.session_id not in seen_sids:
                candidates.append((channel, False, channel.tool_server is not None))
                seen_sids.add(channel.session_id)
        try:
            record_paths = sorted(_parked_records_dir().glob("*.json"))
        except OSError:
            record_paths = []
        spawn_key = self._spawn_key()
        now = time.time()
        ttl = _record_ttl()
        for path in record_paths:
            record = _read_parked_record(path)
            if not record or record.get("version") != _PARKED_RECORD_VERSION:
                continue
            if record.get("spawn_key") != spawn_key:
                continue
            sid = str(record.get("session_id") or "").strip()
            if not sid or sid in seen_sids:
                continue
            try:
                parked_at = float(record.get("parked_at") or 0)
                count = int(record.get("count") or 0)
                digest = bytes.fromhex(str(record.get("digest") or ""))
                message_hashes = tuple(str(item) for item in record.get("message_hashes") or ())
                context_hashes = {str(k): str(v) for k, v in (record.get("context_hashes") or {}).items()}
                call_ids = tuple(str(item) for item in record.get("call_ids") or ())
                nonces = frozenset(str(item) for item in record.get("nonces") or ())
            except (AttributeError, TypeError, ValueError):
                continue
            if not digest or count <= 0 or len(message_hashes) != count or now - parked_at > ttl:
                continue
            detached = _Continuation(
                stack=contextlib.ExitStack(), session={}, request=None,
                proc=None,  # type: ignore[arg-type]
                session_id=sid, app_data_dir=_record_app_dir(record), count=count, digest=digest,
                call_ids=call_ids, message_hashes=message_hashes, context_hashes=context_hashes,
                nonces=nonces, scope=str(record.get("scope") or ""),
                interrupted=record.get("interrupted") is True,
                fork_points=self._parse_fork_points(record.get("fork_points")))
            candidates.append((detached, detached.scope == turn.scope, record.get("mcp") is True))
            seen_sids.add(sid)

        chosen: tuple[_Continuation, list[dict[str, Any]], int, str, tuple[str, ...], bool] | None = None
        for source, same_scope, source_mcp in candidates:
            match = self._fork_candidate_tail(
                source, full_messages, turn, kwargs,
                same_scope=same_scope, source_mcp=source_mcp, want_mcp=want_mcp)
            if match is not None:
                tail, fp_count, fp_msg_id, prefix_hashes = match
                if chosen is None or fp_count > chosen[2]:
                    chosen = (source, tail, fp_count, fp_msg_id, prefix_hashes, source_mcp)
        if chosen is None:
            return None
        source, tail, fp_count, fp_msg_id, prefix_hashes, source_mcp = chosen
        budget = _timeout_seconds(kwargs.get("timeout"))
        stack = contextlib.ExitStack()
        token = _TURN.set(turn)
        try:
            session, request = self._enter_forked_session(
                stack, budget if budget is not None else 120.0,
                source_session_id=source.session_id, fork_message_id=fp_msg_id,
                turn=turn, mcp=source_mcp)
        except Exception as exc:
            logger.info("%s session/fork from %s failed (%s); falling back.", self.label, source.session_id, exc)
            turn.tool_server = None
            stack.close()
            return None
        finally:
            _TURN.reset(token)
        new_sid = str(session.get("sessionId") or "").strip()
        detail: dict[str, Any] = {}
        digest = self._continuation_digest(
            full_messages[:fp_count], scope=turn.scope, model=kwargs.get("model"),
            effort=turn.effort, tools=kwargs.get("tools"), tool_choice=kwargs.get("tool_choice"),
            detail=detail, known_hashes=prefix_hashes)
        channel = _Continuation(
            stack=stack, session=session, request=request, proc=turn.proc,
            session_id=new_sid, app_data_dir=turn.managed_app_data_dir, count=fp_count,
            digest=digest, call_ids=(), message_hashes=tuple(detail.get("messages") or prefix_hashes),
            context_hashes=dict(detail.get("context") or {}), nonces=source.nonces, scope=turn.scope,
            tool_server=turn.tool_server, agent_capabilities=dict(turn.agent_capabilities), fork_points=())
        turn.prefix_hashes = prefix_hashes
        turn.prefix_count = fp_count
        turn.tail_roles = tuple(str(message.get("role") or "") for message in tail)
        turn.adopted = True
        at_msg = f" (messageId {fp_msg_id})" if fp_msg_id else ""
        logger.info("%s forked agy session %s at message %d%s.", self.label, source.session_id, fp_count, at_msg)
        return channel, tail

    def _enter_session(
        self, stack: contextlib.ExitStack, timeout_seconds: float, *,
        allow_file_requests: bool = False, turn: _Turn | None = None,
    ) -> tuple[dict[str, Any], Any]:
        if turn is not None and self._offers_mcp_tools(turn):
            server = turn.tool_server = stack.enter_context(ToolServer(turn.tool_schemas))
            try:
                return self._enter_with_flag_retry(
                    stack, timeout_seconds, turn=turn,
                    make_context=lambda remaining: self._own_session(
                        "", remaining, server, park=math.isinf(timeout_seconds)))
            except _McpUnavailable as exc:
                logger.warning("%s Hermes' tools stay on the text bridge: %s", self.label, exc)
                self._mcp_refused, turn.tool_server = True, None
        return self._enter_with_flag_retry(
            stack, timeout_seconds, turn=turn,
            make_context=lambda remaining: self._session(
                remaining, allow_file_requests=allow_file_requests))

    def list_model_entries(self, *, timeout_seconds: float = 30.0) -> list[dict[str, str]]:
        """``[{id, label, note}]`` from the account's ``session/new`` model option, or from the
        legacy ``models.availableModels`` list when the agent offers only that (as
        :func:`model_selection` accepts)."""
        turn = _Turn()
        token = _TURN.set(turn)
        session_id = ""
        request: Any = None
        stack = contextlib.ExitStack()
        try:
            session, request = self._enter_session(stack, timeout_seconds, allow_file_requests=False, turn=turn)
            session_id = str(session.get("sessionId") or "").strip()
            option = _config_option(session, "model")
            if option is not None:
                rows = [(opt.get("value"), opt.get("name")) for opt in option.get("options") or []
                        if isinstance(opt, dict)]
            else:
                rows = [(item.get("modelId"), item.get("name"))
                        for item in ((session.get("models") or {}).get("availableModels") or [])
                        if isinstance(item, dict)]
            entries: list[dict[str, str]] = []
            for raw_id, raw_label in rows:
                if not raw_id:
                    continue
                model_id = str(raw_id).strip()
                if not model_id:
                    continue
                label = _safe_group_name(raw_label if isinstance(raw_label, str) else model_id) or model_id
                entries.append({"id": model_id, "label": label, "note": ""})
            entries.sort(key=lambda entry: 0 if entry["id"].lower().startswith("gemini-") else 1)
            return entries
        finally:
            try:
                try:
                    if turn.proc is not None and session_id and request is not None and not self._turn_stopped(turn):
                        with contextlib.suppress(Exception):
                            _send_session_close(turn.proc, session_id, request=request)
                finally:
                    with contextlib.suppress(Exception):
                        stack.close()
                _discard_conversation(turn.managed_app_data_dir, session_id)
            finally:
                _TURN.reset(token)

    def list_models(self, *, timeout_seconds: float = 15.0) -> list[str]:
        """Return advertised model ids while honouring isolation, startup fallback and cleanup."""
        return [entry["id"] for entry in self.list_model_entries(timeout_seconds=timeout_seconds)]

    def _pin_default_mode(self, session: dict[str, Any], session_id: str, request: Any) -> None:
        """Pin the session mode to ``default`` or raise: agy's native tools must never run unasked."""
        mode_option = _config_option(session, "mode")
        offered = _option_values(mode_option)
        current = (mode_option or {}).get("currentValue")
        if "default" not in offered:
            raise RuntimeError(
                f"{self.label} does not offer session mode 'default' (offered: {offered or 'none'}; current: "
                f"{current!r}), so the request was stopped: Hermes will not run agy's native tools in a mode "
                "that may edit without asking.")
        if current == "default":
            return
        try:
            pinned = request("session/set_config_option",
                             {"sessionId": session_id, "configId": "mode", "value": "default"})
        except TimeoutError:
            raise
        except (RuntimeError, OSError) as exc:
            raise RuntimeError(
                f"{self.label} could not pin session mode to 'default' (it stays {current!r}), so the request "
                f"was stopped: {exc}") from exc
        if isinstance(pinned, dict) and isinstance(pinned.get("configOptions"), list):
            now = (_config_option({"configOptions": pinned["configOptions"]}, "mode") or {}).get("currentValue")
            if now is not None and now != "default":
                raise RuntimeError(
                    f"{self.label} kept session mode {now!r} after the pin to 'default', so the request was stopped.")

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        turn = _TURN.get() or _Turn()
        reusing = bool(turn.channel and turn.channel.count)
        session_started = time.perf_counter()
        eligible = bool(turn.scope and reuse_enabled())
        if not reuse_enabled():
            self._sweep_parked_records()  # nothing parks any more, which is when old ones are swept
        continuing = reusing or eligible
        timer = self._round_timer(turn, timeout_seconds) if continuing else None
        timeout_text = f"Timed out waiting for {self.label} response within {timeout_seconds:.3f} seconds."
        one_shot_stack: contextlib.ExitStack | None = None
        request: Any = None
        session_id = ""
        success = False
        try:
            if reusing:
                channel = turn.channel
                if channel is None:  # pragma: no cover - reusing implies it, kept as a fail-closed guard
                    raise RuntimeError("Antigravity ACP continuation is unavailable.")
                session, request = channel.session, channel.request
                session_id = channel.session_id or str(session.get("sessionId") or "").strip()
                if not turn.adopted:
                    turn.agent_capabilities = dict(channel.agent_capabilities)
            else:
                stack = contextlib.ExitStack()
                try:
                    budget = math.inf if eligible else timeout_seconds
                    # The base context manager has one total deadline, which cannot survive
                    # parking. Eligible sessions enforce the budget with the per-round timer
                    # above instead; the stack still owns exactly the base session teardown.
                    session, request = self._enter_session(stack, budget, allow_file_requests=False, turn=turn)
                except Exception:
                    stack.close()
                    raise
                session_id = str(session.get("sessionId") or "").strip()
                if eligible:
                    if turn.proc is None:
                        stack.close()
                        raise RuntimeError("Antigravity ACP process was not tracked.")
                    turn.channel = _Continuation(
                        stack, session, request, turn.proc, session_id=session_id,
                        app_data_dir=turn.managed_app_data_dir, tool_server=turn.tool_server,
                        agent_capabilities=dict(turn.agent_capabilities))
                else:
                    one_shot_stack = stack

            session_request = request

            def request(method: str, params: dict[str, Any], **options: Any) -> Any:
                # Only a prompt's updates are this round's: see _PROMPTING.
                prompting = _PROMPTING.set(method == "session/prompt")
                try:
                    return session_request(method, params, **options)
                finally:
                    _PROMPTING.reset(prompting)

            if self._turn_stopped(turn):
                raise RuntimeError("Antigravity ACP request was cancelled.")
            # An adopted session was loaded with agy's default model/effort/mode (session/load
            # does not restore the parked session's config), so it takes the fresh-session
            # setup below even though its transcript continues like a reuse hit.
            if not reusing or turn.adopted:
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
                    # Not a setup failure: every fresh session falls back to the same default, so a
                    # parked one stays equivalent. Blocking reuse here resent the whole transcript
                    # every round. Warn once per model instead of once per round.
                    if model not in self._unoffered_models:
                        self._unoffered_models.add(model)
                        logger.warning("%s does not offer model %r; using the session default.", self.label, model)
                turn.model = chosen
                effort = suffix_effort or turn.effort
                level_option = _config_option(session, "thought_level")
                levels = _option_values(level_option)
                thought_levels = tuple(levels)
                # The level the final answer runs at: the session default unless set below. A split
                # prompt's ACK parts drop to low and come back to exactly this level.
                thought_level = str((level_option or {}).get("currentValue") or "")
                selected_level = _select_thought_level(effort, levels)
                if selected_level and selected_level != thought_level:
                    if selected_level != effort:
                        logger.debug("%s does not offer thought_level %r; clamping to %r.",
                                     self.label, effort, selected_level)
                    try:
                        request("session/set_config_option",
                                {"sessionId": session_id, "configId": "thought_level", "value": selected_level})
                        thought_level = selected_level
                    except (RuntimeError, TimeoutError, OSError) as exc:
                        logger.warning("%s thought_level %r failed; using the session default: %s", self.label, selected_level, exc)
                        turn.setup_ok = False
                        thought_level = ""  # the session's level is unknown: leave it alone
                elif selected_level and selected_level != effort:
                    logger.debug("%s does not offer thought_level %r; keeping %r.",
                                 self.label, effort, selected_level)
                # Neither case below is a setup failure: a model without that level runs at its own
                # default in every fresh session too, so a parked session stays equivalent and may be
                # reused. Only a failed RPC leaves the state unknown. (A session already at the
                # requested level needs no round-trip at all and lands in none of the branches.)
                elif effort and not levels:
                    # A fixed reasoning budget (the Orchestrator models offer no thought_level at all):
                    # expected for every effort Hermes sends, so not worth a warning.
                    logger.debug("%s model %r has a fixed reasoning budget; ignoring effort %r.",
                                 self.label, chosen or model, effort)
                elif effort and selected_level is None:
                    logger.warning("%s does not offer thought_level %r; using the session default.", self.label, effort)
                # Pin the session mode to "default" (ask-before-edits), fail-closed: the mode is the
                # only mechanical brake on agy's native tools — in "accept-edits" they edit without
                # asking anyone — and the session would otherwise inherit whatever mode the user's
                # own agy settings default to. A session that cannot be pinned is not used.
                self._pin_default_mode(session, session_id, request)
                if turn.channel is not None:
                    turn.channel.thought_levels, turn.channel.thought_level = thought_levels, thought_level
                turn.adopted = False
            elif channel is not None:
                thought_levels, thought_level = channel.thought_levels, channel.thought_level
            else:  # pragma: no cover - reusing implies a channel (checked above)
                thought_levels, thought_level = (), ""
            if timing_enabled():
                logger.info("%s timing session+selection=%.3fs", self.label, time.perf_counter() - session_started)
            if reusing:
                retry, turn.retry_notice = turn.retry_notice, ""
                if retry:
                    lead = retry
                elif "user" not in turn.tail_roles:
                    lead = "Continue the same Hermes request using only these new tool results."
                elif "tool" in turn.tail_roles:
                    lead = "Continue the same Hermes conversation with these new tool results and user message."
                else:
                    lead = "Continue the same Hermes conversation with this new user message."
                if channel is not None and channel.notice:
                    lead, channel.notice = f"{channel.notice} {lead}", ""
                # Reuse requires the same tool set (it is in the digest); the full tool/clarify rules
                # are already in turn 1, so each round repeats only a compact form of the call
                # format next to the new turn nonce.
                if turn.tools and turn.tool_server is not None:
                    header = f"{lead} {_reused_mcp_rules()}"
                elif turn.tools:
                    header = (
                        f'{lead} {_reused_tool_rules()} Use this new turn nonce: '
                        f'every tool call in this reply must include "{_NONCE_KEY}": "{turn.nonce}" '
                        "inside its function arguments JSON object (calls without it are discarded)."
                    )
                else:
                    header = lead
                if retry:
                    prompt_text = header  # the session already holds the request being retried
                else:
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
                if turn.tool_server is not None:
                    header = _mcp_header(turn.boundary.get("tool_choice"))
                elif not turn.tools:
                    header = header.replace("Use ACP capabilities to complete tasks.", "Do not use native Antigravity tools.", 1)
                if turn.isolated_workspace:
                    header += f"\n\nHermes working directory: {self._hermes_cwd}"
                header += "\n\n" + _HERMES_FORMAT_OVERRIDE
                if turn.tool_server is not None:
                    header = _with_tool_guidance(header, turn.tools, rule=_MCP_TOOLS_RULE)
                    if aliases := turn.tool_server.aliases():
                        header += "\n\nShortened MCP tool names: " + "; ".join(
                            f"{TOOL_PREFIX}{wire} = {orig}" for wire, orig in aliases.items()
                        )
                else:
                    header = _with_tool_guidance(header, turn.tools, turn.nonce)
                prompt_text = header + separator + transcript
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
            # "Reply only: ACK n" needs no reasoning, so the ACK parts run at low whatever effort the
            # user chose; the final part gets the user's level back. Only when that level is known
            # and offered (else it could not be restored) and low is offered too.
            lowered = bool(len(parts) > 1 and _ACK_THOUGHT_LEVEL in thought_levels
                           and thought_level in thought_levels and thought_level != _ACK_THOUGHT_LEVEL)
            if lowered:
                try:
                    request("session/set_config_option", {"sessionId": session_id, "configId": "thought_level",
                                                          "value": _ACK_THOUGHT_LEVEL})
                except (RuntimeError, OSError) as exc:
                    # Costlier ACKs, nothing worse; the level is restored before the final part either way.
                    logger.warning("%s could not lower thought_level to %r for the ACK parts; they run at %r: %s",
                                   self.label, _ACK_THOUGHT_LEVEL, thought_level, exc)
            for index, part in enumerate(parts[:-1], 1):
                part_text = _part_header(index, len(parts)) + part
                for attempt in (1, 2):
                    if self._turn_stopped(turn):
                        raise RuntimeError("Antigravity ACP request was cancelled.")
                    ack_text: list[str] = []
                    ack = request("session/prompt", {"sessionId": session_id, "prompt": [
                        {"type": "text", "text": part_text}]}, text_parts=ack_text, reasoning_parts=[])
                    usages.append(ack.get("usage") if isinstance(ack, dict) else None)
                    reply = "".join(ack_text)
                    if _acked(reply, index):
                        break
                    # A part only counts as delivered when agy answers with exactly its ACK: a truncated
                    # or refused part used to pass silently and the answer then lacked the middle of the
                    # request. The session now holds a stray reply (and, after a resend, the part
                    # twice), so it is never parked.
                    turn.ack_ok = False
                    if attempt == 1:
                        logger.warning("%s part %d of %d was not ACKed (reply: %.120s); resending it once.",
                                       self.label, index, len(parts), reply)
                        continue
                    raise RuntimeError(
                        f"{self.label} part {index} of {len(parts)} of a split prompt was not acknowledged even "
                        f"after one resend (reply: {reply[:120]!r}), so the request was stopped rather than "
                        "answered with the middle of it missing.")
            if lowered:
                if self._turn_stopped(turn):
                    raise RuntimeError("Antigravity ACP request was cancelled.")
                try:
                    request("session/set_config_option", {"sessionId": session_id, "configId": "thought_level",
                                                          "value": thought_level})
                except (RuntimeError, OSError) as exc:
                    raise RuntimeError(
                        f"{self.label} could not restore thought_level {thought_level!r} after the ACK parts, so "
                        f"the request was stopped rather than answered at {_ACK_THOUGHT_LEVEL!r}: {exc}") from exc
            # The final part's prompt already holds the ACK parts (see _merge_part_usage), so what they
            # cost shows only here.
            ack_usages = [usage for usage in usages if isinstance(usage, dict)]
            if ack_usages:
                logger.info("%s %d ACK prompt(s) used %d prompt tokens, %d of them uncached; Hermes sees only "
                            "the final part's prompt", self.label, len(ack_usages),
                            sum(_prompt_tokens(usage) for usage in ack_usages),
                            sum(_token_count(usage.get("inputTokens")) or 0 for usage in ack_usages))
            if timing_enabled() and usages:
                logger.info("%s timing ack_parts=%d %.3fs", self.label, len(usages), time.perf_counter() - ack_started)
            final = parts[-1] if len(parts) == 1 else _part_header(len(parts), len(parts)) + parts[-1]
            if self._turn_stopped(turn):
                raise RuntimeError("Antigravity ACP request was cancelled.")

            def stop_reply() -> None:
                turn.made_up_round = True
                self._stop_after_calls(turn, session_id)

            # Over MCP a call written as text is none, so nothing after it needs a cut.
            nonces = ((turn.nonce, *(turn.channel.nonces if turn.channel is not None else ()))
                      if turn.nonce and turn.tool_server is None else ())
            live_text = (_LiveParts(turn.events.put, "content", turn.streamed_content, nonces, stop_reply)
                         if turn.events is not None else None)
            live_reasoning = _LiveParts(turn.events.put, "reasoning_content") if turn.events is not None else None
            text_parts = live_text if live_text is not None else _ReplyParts(nonces, stop_reply)
            reasoning_parts: list[str] = live_reasoning if live_reasoning is not None else []
            prompt_started = time.perf_counter()
            prompt_caps = (turn.agent_capabilities.get("promptCapabilities") or {}) if isinstance(turn.agent_capabilities, dict) else {}
            prompt_blocks: list[dict[str, Any]] = [{"type": "text", "text": final}, *turn.images]
            if turn.audio:
                if prompt_caps.get("audio"):
                    prompt_blocks.extend(turn.audio)
                else:
                    logger.warning("%s does not advertise promptCapabilities.audio; skipping %d audio attachment(s).",
                                   self.label, len(turn.audio))
            if turn.resources:
                if prompt_caps.get("embeddedContext") or prompt_caps.get("audio"):
                    prompt_blocks.extend(turn.resources)
                else:
                    logger.warning("%s does not advertise multimodal resource support; skipping %d document attachment(s).",
                                   self.label, len(turn.resources))
            turn.usage_updates.clear()
            turn.session_id = session_id
            self._begin_answer(turn)
            if turn.tool_server is not None:
                turn.tool_server.begin(lambda: self._stop_after_calls(turn, session_id))
            try:
                result = request("session/prompt", {"sessionId": session_id, "prompt": prompt_blocks},
                                 text_parts=text_parts, reasoning_parts=reasoning_parts)
            finally:
                self._end_answer(turn)
                if turn.misrouted_timer is not None:
                    turn.misrouted_timer.cancel()
                    turn.misrouted_timer.join(timeout=1)  # its cancel must not reach the next prompt
                if turn.tool_server is not None:
                    turn.mcp_calls = turn.tool_server.end()
            if turn.interrupted:
                self._hand_over(turn)
                raise RuntimeError("Antigravity ACP request was cancelled.")
            if timing_enabled():
                logger.info("%s timing final_prompt=%.3fs", self.label, time.perf_counter() - prompt_started)
            if live_text is not None:
                live_text.flush_pending()
                turn.dropped_pending = live_text.dropped_pending
                turn.stripped_envelope = live_text.stripped_envelope
                turn.envelope_cut = live_text.envelope_cut
            if live_reasoning is not None:
                live_reasoning.flush_pending()
            turn.result = dict(result) if isinstance(result, dict) else {}
            if (turn.mcp_calls or turn.misrouted_calls or text_parts.cut >= 0) and turn.result.get("stopReason") == "cancelled":
                turn.result["stopReason"] = "end_turn"  # our own cut, right after the calls
            turn.result["usage"] = _context_usage(turn.result.get("usage"), turn.usage_updates)
            if usages:
                turn.result["usage"] = _merge_part_usage([*usages, turn.result["usage"]])
            if turn.timed_out and not self._cancelled:
                raise TimeoutError(timeout_text)
            success = True
            raw_text = "".join(text_parts)
            if text_parts.cut >= 0:
                logger.warning("%s agy wrote the next round itself after its tool calls, made-up results "
                               "included; dropped those %d chars.", self.label, len(raw_text) - text_parts.cut)
                raw_text = raw_text[:text_parts.cut]
            turn.raw_text = raw_text
            return ("" if turn.owned_parse else raw_text), _strip_unfinished_tool_markup("".join(reasoning_parts))
        except Exception as exc:
            if turn.timed_out and not self._cancelled:
                raise TimeoutError(timeout_text) from exc
            raise
        finally:
            if timer is not None:
                timer.cancel()
                if threading.current_thread() is not timer:
                    with contextlib.suppress(RuntimeError):
                        timer.join(timeout=2.0)
            if one_shot_stack is not None:
                try:
                    if (success and turn.proc is not None and session_id and request is not None
                            and not turn.timed_out and not self._turn_stopped(turn)):
                        with contextlib.suppress(Exception):
                            _send_session_close(turn.proc, session_id, request=request)
                finally:
                    try:
                        with contextlib.suppress(Exception):
                            one_shot_stack.close()
                    finally:
                        _discard_conversation(turn.managed_app_data_dir, session_id)
            elif not success:
                self._close_turn_channel(turn, graceful=False)
            if turn.interrupted:
                _finish_hand_over(turn.scope)

    def _create_chat_completion(self, *, stream: bool = False, **kwargs: Any) -> Any:
        source_messages = kwargs.get("messages")
        kwargs["messages"] = _project_tool_results(source_messages)
        if tools := kwargs.get("tools"):
            kwargs["tools"] = [_with_execute_code_hint(tool) for tool in tools]
        offered = _tool_names(kwargs.get("tools"), kwargs.get("tool_choice"))
        scope = kwargs.pop("agy_session_scope", "")
        turn = _Turn(effort=normalize_effort(kwargs.pop("reasoning_effort", None)),
                     tools=offered, nonce=secrets.token_hex(4) if offered else "",
                     scope=scope if isinstance(scope, str) and scope.strip() else "",
                     source_messages=source_messages,
                     tool_schemas=[tool for tool in kwargs.get("tools") or [] if _tool_names([tool], None) & offered])
        return self._stream(turn, kwargs) if stream else self._complete(turn, kwargs)

    @staticmethod
    def _tool_call_rejection_reason(call: Any, tools: frozenset[str], nonce: str = "",
                                    stale: frozenset[str] = frozenset()) -> str | None:
        """Why *call* may not run, or ``None``. ``stale_nonce`` means it carries a nonce this
        session issued in an earlier round: the model wrote it, as quoted markup cannot know one."""
        function = getattr(call, "function", None)
        if getattr(function, "name", "") not in tools:
            return "tool_not_offered"
        try:
            arguments = json.loads(getattr(function, "arguments", "") or "")
        except (TypeError, ValueError, RecursionError):
            return "invalid_json_arguments"
        if not isinstance(arguments, dict):
            return "non_object_arguments"
        if nonce:
            provided = arguments.pop(_NONCE_KEY, None)
            if (not isinstance(provided, str) or not provided.isascii()
                    or not hmac.compare_digest(provided.encode("ascii"), nonce.encode("ascii"))):
                return "stale_nonce" if isinstance(provided, str) and provided in stale else "missing_or_mismatched_nonce"
            # Strip the marker so Hermes tools never receive it. If the call object
            # turns out immutable the marker stays in the string; tools receive one
            # extra unknown argument, which is the lesser failure.
            with contextlib.suppress(Exception):
                function.arguments = json.dumps(arguments)
        return None

    @classmethod
    def _valid_tool_call(cls, call: Any, tools: frozenset[str], nonce: str = "") -> bool:
        return cls._tool_call_rejection_reason(call, tools, nonce) is None

    def _complete(self, turn: _Turn, kwargs: dict[str, Any]) -> Any:
        full_messages = list(kwargs.get("messages") or [])
        digest_model = kwargs.get("model")
        digest_tools = kwargs.get("tools")
        digest_choice = kwargs.get("tool_choice")
        turn.boundary = {"messages": full_messages, "model": digest_model, "tools": digest_tools,
                         "tool_choice": digest_choice}
        _wait_hand_over(turn.scope)
        # Only this scope's parked session is consulted. A scopeless request (titles, summaries)
        # runs one-shot and never closes or evicts another conversation's parked session.
        saved = self._take_parked(turn.scope)
        missed_saved: _Continuation | None = None
        wire_source = full_messages
        tail: list[dict[str, Any]] | None = None
        miss_logged = False
        if saved is not None:
            tail, miss = self._continuation_tail(saved, full_messages, turn, kwargs)
            if tail is None:
                logger.info("%s reuse miss (%s); sending the full transcript (%d messages) to a fresh session.",
                            self.label, miss, len(full_messages))
                miss_logged = True
                missed_saved = saved
                saved = None
        try:
            if saved is None and turn.scope and reuse_enabled():
                if missed_saved is None:
                    # No live session in this client: another one, or this one before an idle expiry, may have
                    # left one on disk for this conversation. Any failure inside is a miss.
                    adopted = self._adopt_parked(turn, full_messages, kwargs)
                    if adopted is not None:
                        saved, tail = adopted
                if saved is None and len(full_messages) >= 2:
                    if missed_saved is not None:
                        fork_source: _Continuation | None = missed_saved
                        fork_mcp: bool | None = missed_saved.tool_server is not None
                    elif turn.missed_adopted is not None:
                        fork_source, fork_mcp = turn.missed_adopted
                    else:
                        fork_source, fork_mcp = None, None
                    forked = self._try_fork_parked(
                        turn, full_messages, kwargs, same_scope_saved=fork_source, same_scope_mcp=fork_mcp)
                    if forked is not None:
                        saved, tail = forked
        finally:
            if missed_saved is not None:
                self._close_channel(missed_saved)
            if turn.missed_adopted is not None:
                missed_detached, _ = turn.missed_adopted
                turn.missed_adopted = None
                _discard_conversation(missed_detached.app_data_dir, missed_detached.session_id)
        if saved is not None and tail is not None:
            with self._active_process_lock:
                stopped = turn.stopped or self._cancelled
                if not stopped:
                    turn.channel = saved
                    turn.proc = saved.proc
                    turn.managed_app_data_dir = saved.app_data_dir
                    turn.tool_server = saved.tool_server
                    if not turn.adopted:
                        turn.agent_capabilities = dict(saved.agent_capabilities)
            if stopped:
                self._close_channel(saved)
                raise RuntimeError("Antigravity ACP request was cancelled.")
            wire_source = tail
        elif saved is None and not miss_logged:
            if turn.scope and reuse_enabled() and any(isinstance(item, dict) and item.get("role") == "assistant"
                                                      for item in full_messages):
                others = len(self._parked)
                miss = (f"the parked session on disk was not used: {turn.adopt_miss}" if turn.adopt_miss
                        else "no parked session" if not others else
                        f"no parked session for this conversation; {others} other conversation(s) parked")
                logger.info("%s reuse miss (%s); sending the full transcript (%d messages) "
                            "to a fresh session.", self.label, miss, len(full_messages))
        if turn.source_messages is not None and (wire_source is full_messages or turn.tool_server is not None):
            # A fresh session holds none of the model's earlier calls, and MCP tool-result rounds
            # benefit from naming each result's arguments as well.
            projected_with_args = _project_tool_results(turn.source_messages, with_arguments=True)
            if wire_source is full_messages:
                wire_source = projected_with_args
            elif len(projected_with_args) >= len(wire_source):
                wire_source = projected_with_args[len(projected_with_args) - len(wire_source):]
        raw_timeout = kwargs.get("timeout")
        timeout_budget = _timeout_seconds(raw_timeout)
        extract_started = time.monotonic()
        image_budget = (min(timeout_budget, _IMAGE_TURN_TIMEOUT_CAP_SECONDS)
                        if timeout_budget is not None else _IMAGE_TURN_TIMEOUT_CAP_SECONDS)
        image_deadline = extract_started + max(image_budget, 0.1)
        try:
            wire_messages, turn.images, turn.audio, turn.resources = _extract_media(
                wire_source, deadline=image_deadline, cancel_check=lambda: self._turn_stopped(turn),
            )
        except BaseException:
            self._close_turn_channel(turn)
            raise
        kwargs = dict(kwargs)
        kwargs["messages"] = wire_messages
        if timeout_budget is not None:
            elapsed = time.monotonic() - extract_started
            remaining = timeout_budget - elapsed
            if remaining <= 0:
                self._close_turn_channel(turn)
                raise TimeoutError(f"Timed out preparing images for {self.label} within {timeout_budget:.3f} seconds.")
            if elapsed >= 0.01:
                kwargs["timeout"] = remaining
        turn.owned_parse = True
        first_usage: Any = None  # set once the in-session retry has run
        fallback: Any = None  # the first, empty completion, returned as before if the retry fails
        session_envelope_cut = False
        while True:
            token = _TURN.set(turn)
            turn_started = time.perf_counter()
            try:
                try:
                    completion = super()._create_chat_completion(stream=False, **kwargs)
                except Exception:
                    self._close_turn_channel(turn)
                    with self._active_process_lock:
                        halted = self._cancelled or turn.interrupted or (turn.stopped and not turn.timed_out)
                    if fallback is None or halted:  # a cancel or stop still surfaces as an error
                        raise
                    logger.warning("%s in-session retry failed; returning the empty reply instead.",
                                   self.label, exc_info=True)
                    completion = fallback
                except BaseException:
                    self._close_turn_channel(turn)
                    raise
            finally:
                _TURN.reset(token)
                if timing_enabled():
                    logger.info("%s timing turn_total=%.3fs", self.label, time.perf_counter() - turn_started)
            if completion is fallback:
                break
            try:
                if first_usage is not None:
                    # The retry's prompt already holds the first attempt's; only their output adds up.
                    turn.result["usage"] = _merge_part_usage([first_usage, turn.result.get("usage")])
                completion.usage = _usage(turn.result.get("usage"))
                choice = completion.choices[0]
                message = choice.message
                raw_text, raw_env_stripped, raw_env_cut = _strip_leaked_envelopes(turn.raw_text)
                shapes: list[str] = []
                calls, cleaned_content, malformed_count, extra_stripped = _extract_and_clean_tool_calls(raw_text, shapes)
                if turn.tool_server is not None:
                    # Here a call is one the model made on the MCP server. Call markup in the text is
                    # none, whatever it says: it is hidden as usual and never runs.
                    if calls or malformed_count:
                        logger.warning("%s ignored %d <tool_call> block(s) in the text of a session whose tools "
                                       "travel over MCP.", self.label, len(calls) + malformed_count)
                    calls, malformed_count, extra_stripped, turn.dropped_pending = [], 0, False, False
                cleaned_content, cleaned_env_stripped, cleaned_env_cut = _strip_leaked_envelopes(cleaned_content)
                envelope_stripped = turn.stripped_envelope or raw_env_stripped or cleaned_env_stripped
                if envelope_stripped:
                    logger.warning("%s stripped leaked Antigravity prompt envelope markup from reply content.", self.label)
                if turn.envelope_cut or raw_env_cut or cleaned_env_cut:
                    # A cleanly closed envelope is removed and the reply parks as usual; one that
                    # never closed may have swallowed reply text, so that session is not reused.
                    session_envelope_cut = True
                if malformed_count:
                    logger.warning("%s dropped %d malformed tool call block(s)%s.", self.label, malformed_count,
                                   f": {'; '.join(shapes[:3])}" if shapes else "")
                unfinished_stripped = turn.dropped_pending or extra_stripped
                if unfinished_stripped:
                    logger.warning("%s stripped unfinished tool call markup from reply content.", self.label)
                message.content = cleaned_content or None
                valid: list[Any] = [
                    _build_tool_call(call_id=f"acp_call_{number}", name=name,
                                     arguments=json.dumps(arguments, ensure_ascii=False))
                    for number, (name, arguments) in enumerate(turn.mcp_calls, 1)]
                rejections: dict[str, int] = {}
                stale = turn.channel.nonces if turn.channel is not None else frozenset()
                # Without a nonce (no tools offered) nothing the reply wrote is authenticated.
                session_nonces = tuple(n for n in (turn.nonce, *stale) if n) if turn.nonce else ()
                silent = 0  # discarded markup with no nonce of this session: possibly quoted
                call_marks = 0
                misrouted = list(turn.misrouted_calls.values())
                request_text: str | None = None  # built only when a call lacks the turn nonce
                for call in calls:
                    raw_arguments = str(getattr(getattr(call, "function", None), "arguments", "") or "")
                    marks = _nonce_marks(raw_arguments, session_nonces)
                    call_marks += marks
                    reason = self._tool_call_rejection_reason(call, turn.tools, turn.nonce, stale)
                    if reason is None:
                        valid.append(call)
                    elif reason in ("missing_or_mismatched_nonce", "stale_nonce") and _plain_call(call) in misrouted:
                        pass  # the same call, made on agy's own channel too, runs below
                    else:
                        authored = bool(marks)
                        if not authored and reason == "missing_or_mismatched_nonce":
                            # Arguments found nowhere in what this request showed agy cannot have
                            # been copied from it: the model wrote the call and only forgot the nonce.
                            if request_text is None:
                                request_text = _request_text(full_messages)
                            authored = not _quoted_in(raw_arguments, request_text)
                        if reason in _DISCARD_REASONS and authored:
                            key = ("stale_nonce_repeat" if reason == "stale_nonce"
                                   and _repeats_earlier_call(call, full_messages) else reason)
                            rejections[key] = rejections.get(key, 0) + 1
                        else:
                            silent += 1
                        _, call_name = _call_fields(call)
                        safe_name = (call_name or "<unnamed>")[:120]
                        logger.warning("%s dropped tool call %r (%s).", self.label, safe_name, reason)
                written = [_plain_call(call) for call in valid]
                valid += [_build_tool_call(call_id=f"acp_call_{number}", name=name,
                                           arguments=json.dumps(arguments, ensure_ascii=False))
                          for number, (name, arguments) in enumerate(misrouted, 1)
                          if (name, arguments) not in written]
                # Malformed or unfinished markup is the model's own only if it carries a session nonce
                # that is neither in the prose nor in a parsed call.
                authored_markup = (_nonce_marks(raw_text, session_nonces) - call_marks
                                   - _nonce_marks(cleaned_content, session_nonces)) > 0
                if (malformed_count or unfinished_stripped) and not authored_markup:
                    silent += 1
                discarded = _discard_summary(rejections, malformed_count if authored_markup else 0,
                                             unfinished_stripped and authored_markup)
                raw_finish = _FINISH_REASONS.get(str(turn.result.get("stopReason") or ""), "stop")
                visible_content = ("".join(turn.streamed_content) + (message.content or "")).strip()
                budget_left = (None if timeout_budget is None
                               else timeout_budget - (time.monotonic() - extract_started))
                if (discarded and not silent and not valid and not visible_content and first_usage is None
                        and raw_finish == "stop" and (budget_left is None or budget_left > 1.0)
                        and not turn.made_up_round and self._can_continue(turn)):
                    # Hermes would see an empty reply, nudge, and resend the whole transcript twice
                    # (once with its request-only hint, once without). Ask once in this session,
                    # within what is left of the caller's timeout.
                    logger.info("%s reply had no usable tool call (%s); retrying once in the same agy session.",
                                self.label, discarded)
                    first_usage = turn.result.get("usage") or {}
                    message.tool_calls = []
                    choice.finish_reason = raw_finish
                    fallback = completion
                    if budget_left is not None:
                        kwargs["timeout"] = budget_left
                    channel = turn.channel
                    if channel is not None and not channel.count:
                        channel.count = len(full_messages)  # take _run_prompt's continuation path
                    old_nonce = "stale_nonce" in rejections or "stale_nonce_repeat" in rejections
                    turn.retry_notice = (f"Your previous reply produced no tool call Hermes could run: {discarded}. "
                                         f"None of it ran{' this round' if old_nonce else ''}. Continue the same Hermes "
                                         f"request. {_discard_guard(rejections)}")
                    turn.images = []
                    turn.audio = []
                    turn.resources = []
                    turn.dropped_pending = False
                    turn.stripped_envelope = False
                    turn.envelope_cut = False
                    continue
                limit = max_tool_calls()
                dropped = max(0, len(valid) - limit)
                if dropped:
                    logger.warning("%s ran the first %d of %d tool calls in one reply; dropped %d (limit %d).",
                                   self.label, limit, len(valid), dropped, limit)
                valid = _split_batched_calls(valid[:limit])
                if dropped:
                    _mark_capped(valid[-1], dropped)
                message.tool_calls = valid
                _uniquify_call_ids(valid, full_messages)
                if message.content and message.tool_calls and _SELF_TALK.search(message.content):
                    reasoning = "\n".join(part for part in (getattr(message, "reasoning_content", None), message.content) if part)
                    message.reasoning = message.reasoning_content = reasoning
                    message.content = None
                choice.finish_reason = "tool_calls" if message.tool_calls else raw_finish

                turn.reusable = False
                channel = turn.channel
                ids = [_call_fields(call)[0] for call in valid]
                # A reply missing some calls still parks: agy is told next round what did not run,
                # which costs a sentence where a fresh session resends the whole transcript.
                can_park_tools = bool(raw_finish == "stop" and valid and all(ids) and len(set(ids)) == len(ids))
                can_park_final = bool(raw_finish == "stop" and not valid and visible_content)
                blocked = ""
                if channel is None:
                    pass  # one-shot request: nothing to park
                elif not turn.ack_ok:
                    blocked = "a prompt part was not acknowledged"
                elif not turn.setup_ok:
                    blocked = "model, effort or mode setup failed"
                elif turn.timed_out:
                    blocked = "the round timed out"
                elif raw_finish != "stop":
                    blocked = f"the reply ended with finish reason {raw_finish!r}"
                elif turn.made_up_round:
                    blocked = "agy holds a made-up round Hermes never saw"
                elif silent:
                    blocked = "dropped tool markup carries no nonce of this session, so agy would hold a call Hermes never saw"
                elif session_envelope_cut:
                    blocked = ("the reply leaked Antigravity prompt envelope markup that never closed, "
                               "so reply text may be missing")
                elif not (can_park_tools or can_park_final):
                    blocked = ("the tool call ids are missing or repeated" if valid
                               else "the reply had no usable tool call or text" + (f" ({discarded})" if discarded else ""))
                else:
                    expected = [*full_messages, {"role": "assistant", "content": visible_content,
                                                 "tool_calls": valid if can_park_tools else []}]
                    detail: dict[str, Any] = {}
                    digest = self._continuation_digest(
                        expected, scope=turn.scope, model=digest_model,
                        effort=turn.effort, tools=digest_tools, tool_choice=digest_choice,
                        detail=detail,
                        known_hashes=self._known_hashes(turn, expected))
                    channel.count = len(expected)
                    channel.digest = digest
                    channel.call_ids = tuple(ids) if can_park_tools else ()
                    channel.message_hashes = tuple(detail.get("messages") or ())
                    channel.context_hashes = dict(detail.get("context") or {})
                    if can_park_final and turn.last_message_id:
                        kept = tuple((c, mid) for c, mid in channel.fork_points if c != len(expected))
                        channel.fork_points = (*kept, (len(expected), turn.last_message_id))[-_MAX_FORK_POINTS:]
                    notices = [f"[agy-cli: parts of your previous reply did not run: {discarded}. "
                               f"{_discard_guard(rejections)}]"] if discarded else []
                    if turn.misrouted_calls:
                        notices.append(_MISROUTED_NOTICE)
                    if turn.native_tools:
                        notices.append(_native_tools_notice(turn.native_tools, mcp=turn.tool_server is not None))
                    channel.notice = " ".join(notices)
                    if turn.nonce:
                        channel.nonces = channel.nonces | {turn.nonce}
                    turn.reusable = bool(digest)
                    if not digest:
                        blocked = "the transcript cannot be hashed"
                if blocked:
                    logger.info("%s not parking the agy session (%s); the next round starts a fresh session.",
                                self.label, blocked)
            except BaseException:
                self._close_turn_channel(turn)
                raise
            break
        if turn.events is None:
            if turn.reusable:
                self._park_channel(turn)
            else:
                self._close_turn_channel(turn, graceful=not turn.timed_out and not self._turn_stopped(turn))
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
                    yield from self._final_stream_chunks(completion)
                    finished = True
                    return
                field, text = event
                yield self._stream_chunk(kwargs, field, text)
        finally:
            parked = bool(finished and turn.reusable and self._park_channel(turn))
            if not finished and self._interrupt_turn(turn):
                worker.join(timeout=_CANCEL_GRACE_SECONDS + 3.0)  # _run_prompt hands the session over
            elif not finished and turn.scope and reuse_enabled():
                logger.info("%s not parking the agy session (the stream stopped before Hermes took the whole "
                            "reply: an interrupt or an error); the next round starts a fresh session.", self.label)
            with self._active_process_lock:
                graceful_close = finished and not turn.timed_out and not turn.stopped and not self._cancelled
                turn.stopped = True
                proc = turn.proc if turn.proc in self._active_processes else None
            if not parked:
                self._close_turn_channel(turn, graceful=graceful_close)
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

    def _final_stream_chunks(self, completion: Any) -> Any:
        """Emit the OpenAI closing sequence (indexed tool_calls + finish_reason, then usage chunk)."""
        choice = completion.choices[0]
        message = choice.message
        model = getattr(completion, "model", None) or self.placeholder_model
        tool_call_deltas = None
        if message.tool_calls:
            tool_call_deltas = [
                SimpleNamespace(
                    index=index, id=getattr(call, "id", None), type=getattr(call, "type", "function"),
                    function=SimpleNamespace(name=getattr(call.function, "name", None),
                                             arguments=getattr(call.function, "arguments", None)),
                )
                for index, call in enumerate(message.tool_calls)
            ]
        delta = SimpleNamespace(
            role="assistant", content=message.content or None, tool_calls=tool_call_deltas,
            reasoning_content=getattr(message, "reasoning_content", None),
            reasoning=getattr(message, "reasoning", None),
        )
        yield SimpleNamespace(
            model=model, usage=None,
            choices=[SimpleNamespace(index=0, delta=delta, finish_reason=choice.finish_reason or "stop")],
        )
        yield SimpleNamespace(model=model, usage=getattr(completion, "usage", None), choices=[])

    def _stream_chunk(self, kwargs: dict[str, Any], field: str, text: str) -> Any:
        delta = SimpleNamespace(role="assistant", content=text if field == "content" else None,
                                reasoning_content=text if field == "reasoning_content" else None,
                                tool_calls=None)
        return SimpleNamespace(model=kwargs.get("model") or self.placeholder_model, usage=None,
                               choices=[SimpleNamespace(index=0, delta=delta, finish_reason=None)])
