"""Antigravity (agy) model provider for Hermes over ACP stdio.

``agy acp`` speaks the Agent Client Protocol on stdin/stdout. This profile registers it as an
``external_process`` provider; :class:`agy_acp_client.AgyACPClient` adapts it to the OpenAI client
shape Hermes expects. Auth comes from the CLI's own login (``agy login``), never an API key.
"""

from __future__ import annotations

import dataclasses
import hashlib
from typing import Any

from providers import register_provider
from providers.base import ProviderProfile

_FAMILIES = (
    "gemini-4-neon",
    "gemini-4-carbon",
    "gemini-4-hydrogen",
    "gemini-pro-orchestrator-neon",
    "gemini-pro-orchestrator",
    "claude-opus-5-5",
    "claude-sonnet-5-5",
)
# agy runs its Orchestrator models on a fixed reasoning budget: no thought_level, no effort-suffixed ids.
_FIXED_BUDGET_PREFIX = "gemini-pro-orchestrator"


def _fixed_budget(model: str | None) -> bool:
    return str(model or "").strip().startswith(_FIXED_BUDGET_PREFIX)


# Context window agy reports in its usage_update (`size`) per family prefix, agy 1.5.31.
_CONTEXT = (("gemini-", 1_048_576), ("claude-", 1_000_000))


def _requested_effort(reasoning_config: dict | None) -> str | None:
    if not isinstance(reasoning_config, dict) or reasoning_config.get("enabled") is False:
        return None
    return str(reasoning_config.get("effort") or "").strip().lower() or None


class AgyACPProfile(ProviderProfile):
    """Google Antigravity subscription via the signed-in ``agy`` CLI."""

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
        text = str(model or "")
        return next((size for prefix, size in _CONTEXT if text.startswith(prefix)), None)

    def setup_status(self, **kwargs: Any) -> dict[str, Any]:
        from .agy_acp_client import agy_setup_status

        return agy_setup_status(**kwargs)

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

            creds = resolve_external_process_provider_credentials(self.name)
        except Exception:  # older/newer Hermes without this helper: the client resolves the binary itself
            return self.create_client()
        if not str(creds.get("base_url") or "").startswith(("process://", "acp://")):
            return None
        return self.create_client(api_key=creds.get("api_key"), base_url=creds.get("base_url"),
                                  command=creds.get("command"), args=creds.get("args"))

    def discover_models(self, **kwargs: Any) -> list[dict[str, Any]] | None:
        try:
            client = self._client_from_creds()
            return (client.list_model_entries(timeout_seconds=float(kwargs.get("timeout") or 30)) or None) if client else None
        except Exception:
            return None

    def fetch_models(self, *, api_key: str | None = None, base_url: str | None = None, timeout: float = 30.0) -> list[str] | None:
        """Live model ids from a short ``session/new``; None when agy is missing or signed out."""
        try:
            client = self._client_from_creds()
            return (client.list_models(timeout_seconds=timeout) or None) if client else None
        except Exception:
            return None


_CAN_STREAM = hasattr(ProviderProfile, "supports_streaming")
_PROFILE_FIELDS = ({f.name for f in dataclasses.fields(ProviderProfile)}
                   if dataclasses.is_dataclass(ProviderProfile) else set())
# Hide the effort controls of the fixed-budget models in the model picker and `hermes model`.
# Only passed to a Hermes whose profile knows the field: an older one would reject the keyword.
_REASONING_DECLARATIONS = {
    "model_capabilities": {m: {"supports_reasoning": False} for m in _FAMILIES if _fixed_budget(m)},
    "setup_reasoning_efforts": lambda model: () if _fixed_budget(model) else None,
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
    fallback_models=_FAMILIES,
    **({"supports_streaming": True} if _CAN_STREAM else {}),
    **{key: value for key, value in _REASONING_DECLARATIONS.items() if key in _PROFILE_FIELDS},
)

register_provider(agy_cli)
