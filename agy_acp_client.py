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
import logging
import math
import os
import re
import shutil
import signal
import subprocess
from dataclasses import dataclass, field
from typing import Any

from agent.acp_client import ACPClient

logger = logging.getLogger(__name__)

IS_WINDOWS = os.name == "nt"
AGY_MARKER_BASE_URL = "acp://agy"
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
_SECRET_NAME = re.compile(r"(?i)(api[_-]?key|token|secret|password|passwd|credential|private[_-]?key)")


@dataclass
class _Turn:
    effort: str | None = None
    result: dict[str, Any] = field(default_factory=dict)
    model: str = ""


_TURN: contextvars.ContextVar[_Turn | None] = contextvars.ContextVar("agy_cli_turn", default=None)


# ── pure helpers ──────────────────────────────────────────────────────────
def resolve_agy_command() -> str:
    return os.getenv("HERMES_AGY_ACP_COMMAND", "").strip() or os.getenv("AGY_CLI_PATH", "").strip() or "agy"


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


def _usage(raw: Any) -> Any:
    from types import SimpleNamespace

    raw = raw if isinstance(raw, dict) else {}

    def count(key: str) -> int:
        return _token_count(raw.get(key)) or 0

    prompt, output = count("inputTokens"), count("outputTokens")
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
    that triggers premature Hermes compression and keeping ``cachedReadTokens <= inputTokens``).
    Output and reasoning tokens are generated per call and summed across parts.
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
        merged["totalTokens"] = merged.get("inputTokens", 0) + merged.get("outputTokens", 0)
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


# ── process environment ───────────────────────────────────────────────────
def hide_window_flags() -> int:
    """Hide the console a Windows child would flash; 0 (required) everywhere else."""
    return getattr(subprocess, "CREATE_NO_WINDOW", 0) if IS_WINDOWS else 0


def _real_home() -> str:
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

    def _spawn(self) -> subprocess.Popen[str]:
        if self._cancelled:
            raise RuntimeError("Antigravity ACP request was cancelled before agy started.")
        logger.info("%s spawning %s %s (cwd=%s)", self.label, self._acp_command, " ".join(self._acp_args), self._acp_cwd)
        try:
            proc = subprocess.Popen(
                [self._acp_command, *self._acp_args], stdin=subprocess.PIPE, stdout=subprocess.PIPE,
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
            cancelled = self._cancelled
        if cancelled:
            self._release_process(proc)
            raise RuntimeError("Antigravity ACP request was cancelled while agy was starting.")
        return proc

    def _terminate_process(self, proc: subprocess.Popen[str]) -> None:  # type: ignore[override]
        kill_process_tree(proc)

    def cancel(self) -> None:
        """Hermes calls this on interrupt and then discards the client, so the latch is permanent."""
        with self._active_process_lock:
            self._cancelled = True
            procs = tuple(self._active_processes)
        for proc in procs:
            self._terminate_process(proc)

    def list_model_entries(self, *, timeout_seconds: float = 30.0) -> list[dict[str, str]]:
        """``[{id, label, note}]`` from the account's ``session/new`` model option."""
        with self._session(timeout_seconds, allow_file_requests=False) as (session, _):
            option = _config_option(session, "model") or {}
            return [{"id": str(o["value"]), "label": str(o.get("name") or o["value"]), "note": ""}
                    for o in (option.get("options") or []) if isinstance(o, dict) and o.get("value")]

    def _run_prompt(self, prompt_text: str, *, timeout_seconds: float, model: str | None = None) -> tuple[str, str]:
        # Only the tagged ACP parser supports nested objects; bare JSON needs string arguments.
        header, separator, transcript = prompt_text.partition("\n\nConversation transcript:")
        header = header.replace(
            "arguments must be a JSON string.\n[",
            "Inside <tool_call> tags, arguments must be a JSON object. "
            "Without those tags, keep arguments as a JSON string.\n[", 1)
        prompt_text = header + separator + transcript
        turn = _TURN.get() or _Turn()
        with self._session(timeout_seconds) as (session, request):
            session_id = str(session.get("sessionId") or "").strip()
            selection, suffix_effort, chosen = model_selection(session, model)
            if selection is not None:
                try:
                    request(*selection)
                except (RuntimeError, TimeoutError, OSError) as exc:
                    logger.warning("%s model selection for %r failed; using the session default: %s", self.label, model, exc)
                    chosen = ""
            elif model and model != self.placeholder_model and not chosen:
                logger.warning("%s does not offer model %r; using the session default.", self.label, model)
            turn.model = chosen
            effort = suffix_effort or turn.effort
            levels = _option_values(_config_option(session, "thought_level"))
            if effort and effort in levels:
                try:
                    request("session/set_config_option",
                            {"sessionId": session_id, "configId": "thought_level", "value": effort})
                except (RuntimeError, TimeoutError, OSError) as exc:
                    logger.warning("%s thought_level %r failed; using the session default: %s", self.label, effort, exc)
            elif effort:
                logger.warning("%s does not offer thought_level %r; using the session default.", self.label, effort)
            limit = max_prompt_bytes()
            parts = split_prompt(prompt_text, limit - _PART_HEADER_RESERVE) if _utf8_len(prompt_text) > limit else [prompt_text]
            if len(parts) > 1:
                logger.info("%s prompt is %d bytes, over the %d-byte single-message limit; sending it in %d parts",
                            self.label, _utf8_len(prompt_text), limit, len(parts))
            usages: list[Any] = []
            for index, part in enumerate(parts[:-1], 1):
                if self._cancelled:
                    raise RuntimeError("Antigravity ACP request was cancelled.")
                ack = request("session/prompt", {"sessionId": session_id, "prompt": [
                    {"type": "text", "text": _part_header(index, len(parts)) + part}]}, text_parts=[], reasoning_parts=[])
                usages.append(ack.get("usage") if isinstance(ack, dict) else None)
            final = parts[-1] if len(parts) == 1 else _part_header(len(parts), len(parts)) + parts[-1]
            text_parts: list[str] = []
            reasoning_parts: list[str] = []
            result = request("session/prompt", {"sessionId": session_id, "prompt": [{"type": "text", "text": final}]},
                             text_parts=text_parts, reasoning_parts=reasoning_parts)
            turn.result = dict(result) if isinstance(result, dict) else {}
            if usages:
                turn.result["usage"] = _merge_part_usage([*usages, turn.result.get("usage")])
            return "".join(text_parts), "".join(reasoning_parts)

    def _create_chat_completion(self, *, stream: bool = False, **kwargs: Any) -> Any:
        if tools := kwargs.get("tools"):
            kwargs["tools"] = [_with_execute_code_hint(tool) for tool in tools]
        turn = _Turn(effort=normalize_effort(kwargs.pop("reasoning_effort", None)))
        token = _TURN.set(turn)
        try:
            completion = super()._create_chat_completion(stream=False, **kwargs)
        finally:
            _TURN.reset(token)
        completion.usage = _usage(turn.result.get("usage"))
        choice = completion.choices[0]
        if choice.finish_reason != "tool_calls":
            choice.finish_reason = _FINISH_REASONS.get(str(turn.result.get("stopReason") or ""), "stop")
        if not stream:
            return completion
        from agent.acp_openai_bridge import completion_to_stream_chunks

        return completion_to_stream_chunks(completion)
