"""Antigravity (agy) model provider for Hermes over ACP stdio.

``agy acp`` speaks the Agent Client Protocol on stdin/stdout. This profile registers it as an
``external_process`` provider; :class:`agy_acp_client.AgyACPClient` adapts it to the OpenAI client
shape Hermes expects. Auth comes from the CLI's own login (``agy login``), never an API key.
"""

from __future__ import annotations

import dataclasses
import hashlib
import threading
import time
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

# agy runs its Orchestrator models on a fixed reasoning budget: no thought_level, no effort-suffixed ids.
_FIXED_BUDGET_PREFIX = "gemini-pro-orchestrator"
_MODELS_CACHE_TTL_SECONDS = 300.0
_STATUS_TRUE_TTL_SECONDS = 60.0


def _fixed_budget(model: str | None) -> bool:
    return str(model or "").strip().startswith(_FIXED_BUDGET_PREFIX)


# Context window agy reports in its usage_update (`size`) per family prefix, agy 1.5.31.
_CONTEXT = (("gemini-", 1_048_576), ("claude-", 1_000_000))


def _requested_effort(reasoning_config: dict | None) -> str | None:
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    return str(reasoning_config.get("effort") or "").strip().lower() or None


def _classify_error(*args: Any, **kwargs: Any) -> Any:
    from .agy_acp_client import classify_agy_error

    return classify_agy_error(*args, **kwargs)


def _auth_handler(action: str, args: Any) -> bool:
    from .agy_acp_client import fetch_agy_usage

    if action == "add":
        print("Antigravity (agy-cli) uses the CLI's own login. Run `agy login` to sign in.")
        return True
    if action == "logout":
        print("Antigravity (agy-cli) uses the CLI's own login. Run `agy logout` to sign out.")
        return True
    if action == "status":
        status = agy_cli.setup_status(force_refresh=True)
        if not status.get("available"):
            print(f"agy-cli: unavailable ({status.get('detail') or 'agy binary not found'})")
            return True
        if not status.get("logged_in"):
            print(f"agy-cli: logged out ({status.get('detail') or 'run `agy login`'})")
            return True
        print("agy-cli: logged in")
        login_cmd = status.get("login_command")
        if isinstance(login_cmd, list) and login_cmd:
            print(f"  binary: {login_cmd[0]}")
        snap = fetch_agy_usage(agy_cli.name)
        windows = getattr(snap, "windows", ()) or ()
        for window in windows:
            label = getattr(window, "label", "")
            used = getattr(window, "used_percent", None)
            if label and isinstance(used, (int, float)):
                print(f"  {label}: {100.0 - float(used):.1f}% remaining")
        return True
    return False


class AgyACPProfile(ProviderProfile):
    """Google Antigravity subscription via the signed-in ``agy`` CLI."""

    def __init__(self, *args: Any, **kwargs: Any) -> None:
        super().__init__(*args, **kwargs)
        self._probe_lock = threading.Lock()
        self._models_cache: dict[tuple[str, str, str, tuple[str, ...]], tuple[float, list[dict[str, Any]]]] = {}
        self._models_inflight: dict[tuple[str, str, str, tuple[str, ...]], threading.Event] = {}
        self._status_cache: dict[tuple[str, str], tuple[float, dict[str, Any]]] = {}

    def create_client(self, **client_kwargs: Any) -> Any:
        from .agy_acp_client import AgyACPClient

        # Forward command/args only when the caller resolved them, so the env overrides still apply.
        forwarded = {k: v for k, v in client_kwargs.items() if k not in ("command", "args")}
        forwarded.setdefault("base_url", self.base_url)
        if isinstance(command := client_kwargs.get("command"), str) and command.strip():
            forwarded["command"] = command.strip()
        if args := client_kwargs.get("args"):
            forwarded["args"] = list(args)
        return AgyACPClient(**forwarded)

    def supported_reasoning_efforts(self, model: str | None) -> tuple[str, ...]:
        from .agy_acp_client import AGY_EFFORTS

        # () is Hermes' "accepts no reasoning parameters"; it answers by name, never by probing agy.
        return () if _fixed_budget(model) else AGY_EFFORTS

    def build_api_kwargs_extras(self, *, reasoning_config: dict | None = None, **context: Any) -> tuple[dict, dict]:
        """Hand Hermes' effort to the client and scope ACP reuse to this Hermes conversation."""
        from .agy_acp_client import normalize_effort

        top_level: dict[str, Any] = {}
        if effort := normalize_effort(_requested_effort(reasoning_config)):
            top_level["reasoning_effort"] = effort
        session_id = context.get("session_id")
        if isinstance(session_id, str) and session_id.strip():
            try:
                from hermes_constants import get_hermes_home

                home = str(get_hermes_home() or "")
            except Exception:
                home = ""
            if home:
                # The opaque scope ties reuse to one conversation in one profile home without
                # putting either identifier on the model-facing wire.
                top_level["agy_session_scope"] = hashlib.sha256(f"{home}\0{session_id}".encode()).hexdigest()
        return {}, top_level

    def get_model_context_length(self, model: str) -> int | None:
        from .agy_acp_client import cached_model_context_length

        text = str(model or "")
        cached = cached_model_context_length(text)
        if cached is not None:
            return cached
        return next((size for prefix, size in _CONTEXT if text.startswith(prefix)), None)

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        from .agy_acp_client import _real_home, agy_setup_status, resolve_agy_executable

        force_refresh = bool(kwargs.pop("force_refresh", False))
        command = kwargs.get("command")
        executable = resolve_agy_executable(command) or str(command or "")
        cache_key = (_real_home(), executable) if executable else None
        if not force_refresh and cache_key is not None:
            with self._probe_lock:
                cached = self._status_cache.get(cache_key)
                if cached is not None and time.monotonic() < cached[0]:
                    return dict(cached[1])
        result = agy_setup_status(**kwargs)
        if result.get("available") and result.get("logged_in") and cache_key is not None:
            with self._probe_lock:
                self._status_cache[cache_key] = (time.monotonic() + _STATUS_TRUE_TTL_SECONDS, dict(result))
        elif cache_key is not None:
            with self._probe_lock:
                self._status_cache.pop(cache_key, None)
        return result

    def account_usage_policy(self):
        return {"fetch_mode": "on_demand", "display_mode": "persistent", "show_in_status": True,
                "summary_label": "Antigravity - Gemini weekly limit"}

    def fetch_account_usage(self, *, api_key=None, base_url=None):
        from .agy_acp_client import fetch_agy_usage

        return fetch_agy_usage(self.name)

    def missing_command_hint(self) -> str | None:
        return "Install the Antigravity CLI (agy) from https://antigravity.google or set HERMES_AGY_ACP_COMMAND."

    def missing_credentials_hint(self) -> str | None:
        return "Run `agy login` to sign in to Antigravity."

    def _client_from_creds(self) -> Any | None:
        try:
            from hermes_cli.auth import resolve_external_process_provider_credentials
        except (ImportError, AttributeError):
            # Older/newer Hermes without this helper: let the client resolve the binary itself.
            return self.create_client()
        creds = resolve_external_process_provider_credentials(self.name)
        if not str(creds.get("base_url") or "").startswith(("process://", "acp://")):
            return None
        return self.create_client(api_key=creds.get("api_key"), base_url=creds.get("base_url"),
                                  command=creds.get("command"), args=creds.get("args"))

    def invalidate_catalog_cache(self) -> None:
        from .agy_acp_client import clear_model_context_cache

        with self._probe_lock:
            self._models_cache.clear()
            self._status_cache.clear()
        clear_model_context_cache()

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        from .agy_acp_client import _real_home

        force_refresh = bool(kwargs.get("force_refresh", False))
        timeout = float(kwargs.get("timeout") or 30)
        try:
            client = self._client_from_creds()
        except Exception:
            return None
        if client is None:
            return None
        try:
            from hermes_constants import get_hermes_home

            home = str(get_hermes_home() or "")
        except Exception:
            home = ""
        cache_key = (home, _real_home(), str(getattr(client, "_acp_command", "")), tuple(getattr(client, "_acp_args", ())))
        event: threading.Event | None = None
        waiter: threading.Event | None = None
        with self._probe_lock:
            now = time.monotonic()
            cached = self._models_cache.get(cache_key)
            if not force_refresh and cached is not None and now < cached[0]:
                client.close()
                return [dict(row) for row in cached[1]]
            waiter = self._models_inflight.get(cache_key)
            if waiter is None:
                if force_refresh or (cached is not None and now >= cached[0]):
                    self._models_cache.pop(cache_key, None)
                event = threading.Event()
                self._models_inflight[cache_key] = event
        if waiter is not None:
            client.close()
            if not waiter.wait(timeout=max(timeout, 1.0)):
                return None
            with self._probe_lock:
                cached = self._models_cache.get(cache_key)
                if cached is not None and time.monotonic() < cached[0]:
                    return [dict(row) for row in cached[1]]
            return None
        try:
            rows = client.list_model_entries(timeout_seconds=timeout) or None
            with self._probe_lock:
                if rows:
                    self._models_cache[cache_key] = (
                        time.monotonic() + _MODELS_CACHE_TTL_SECONDS, [dict(row) for row in rows])
                else:
                    self._models_cache.pop(cache_key, None)
            return rows
        except Exception:
            with self._probe_lock:
                self._models_cache.pop(cache_key, None)
            return None
        finally:
            client.close()
            with self._probe_lock:
                if self._models_inflight.get(cache_key) is event:
                    self._models_inflight.pop(cache_key, None)
            if event is not None:
                event.set()

    def fetch_models(self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 30.0) -> list[str] | None:
        """Live model ids from a cached short ``session/new``; None when agy is missing or signed out."""
        rows = self.discover_models(timeout=timeout)
        if not rows:
            return None
        return [str(row["id"]) for row in rows if isinstance(row, dict) and row.get("id")] or None


_CAN_STREAM = hasattr(ProviderProfile, "supports_streaming")
_PROFILE_FIELDS = ({f.name for f in dataclasses.fields(ProviderProfile)}
                   if dataclasses.is_dataclass(ProviderProfile) else set())
# Declare vision support for any model agy advertises, and hide effort controls on fixed-budget
# Orchestrator models. Rule-based so newly added models work without a hardcoded list.
class _ModelCapabilities(dict[str, dict[str, Any]]):
    def get(self, key: Any, default: Any = None) -> Any:
        if not isinstance(key, str) or not key.strip():
            return default
        return ({"supports_reasoning": False, "supports_vision": True} if _fixed_budget(key)
                else {"supports_vision": True})


_MODEL_CAPABILITIES = _ModelCapabilities()
_OPTIONAL_PROFILE_FIELDS: dict[str, Any] = {
    "supports_streaming": True,
    "supports_vision": True,
    "supports_vision_tool_messages": True,
    "default_aux_model": "gemini-4-hydrogen",
    "ambient_credentials": True,
    "model_capabilities": _MODEL_CAPABILITIES,
    "setup_reasoning_efforts": lambda model: () if _fixed_budget(model) else None,
    "classify_api_error": _classify_error,
    "auth_handler": _auth_handler,
}

agy_cli = AgyACPProfile(
    # "agy", "agy-acp" and "antigravity-acp" are taken by the community antigravity-acp-provider
    # plugin; a unique name with no aliases avoids being shadowed by it.
    name="agy-cli",
    aliases=(),
    display_name="Antigravity (agy CLI)",
    description="Google Antigravity via the signed-in agy CLI (ACP subprocess, no API key)",
    api_mode="chat_completions",
    env_vars=(),
    base_url="process://agy-cli" if _CAN_STREAM else "acp://agy",
    auth_type="external_process",
    supports_health_check=False,
    process_command="agy",
    process_args=("acp",),
    process_command_env_vars=("HERMES_AGY_ACP_COMMAND", "AGY_CLI_PATH"),
    process_args_env_var="HERMES_AGY_ACP_ARGS",
    login_args=("login",),
    # No hardcoded model list: Hermes puts fallback_models ahead of live fetch_models() results,
    # which pins stale ids and pushes newly added models (e.g. gemini-helium) to the bottom.
    fallback_models=(),
    **{key: value for key, value in _OPTIONAL_PROFILE_FIELDS.items() if key in _PROFILE_FIELDS},
)

register_provider(agy_cli)
