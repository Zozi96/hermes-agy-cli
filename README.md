<p align="center">
  <img src="assets/logo.png" alt="Hermes Antigravity CLI plugin" width="320">
</p>

# agy-cli: Antigravity as a Hermes model provider

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin that runs Google Antigravity through its CLI. Hermes talks to `agy acp` over the Agent Client Protocol on stdin/stdout. The CLI's own login (`agy login`) supplies the account, so you need no API key.

Works on Windows, Linux and macOS. Requires Hermes 1.0.0 or later.

## Install

1. Install the Antigravity CLI and sign in:

   ```bash
   agy login
   agy models        # lists models when the login works
   ```

2. Install the plugin:

   ```bash
   hermes plugins install Zozi96/hermes-agy-cli --enable
   ```

   Any Git URL works too (`https://…`, `git@…`, or a local clone: `file:///path/to/clone` on Linux and macOS, `file://C:/path/to/clone` on Windows). Update later with `hermes plugins update agy-cli`.

3. Use it:

   ```bash
   hermes chat -q "hello" --provider agy-cli -m gemini-4-neon
   hermes config set model.provider agy-cli      # make it the default
   hermes config set model.default gemini-4-neon
   ```

Check routing with `-v`: a `Provider fallback:` line means another provider answered.

## Models and reasoning effort

The plugin offers the models your account advertises in `session/new`. With agy 1.6.0: `gemini-4-neon`, `gemini-4-carbon`, `gemini-4-hydrogen`, `gemini-pro-orchestrator-neon`, `gemini-pro-orchestrator`, `claude-opus-5-5`, `claude-sonnet-5-5`.

Hermes' reasoning effort (`--reasoning`, `agent.reasoning_effort`, `/reasoning low|medium|high|xhigh`) becomes agy's `thought_level` (`minimal` maps to `low`, `max` to `xhigh`). The combined ids from `agy models`, such as `gemini-4-neon-low`, also work; the suffix sets the effort. Effort is independent of transcript display: `/reasoning show` and `/reasoning hide` only control whether Hermes shows the client-visible reasoning summaries agy streams; they do not change `thought_level`.

The Orchestrator models (`gemini-pro-orchestrator-neon`, `gemini-pro-orchestrator`) run on a fixed reasoning budget: agy offers them no `thought_level` and no effort-suffixed ids, so the plugin ignores any Hermes effort for them. Hermes' model picker and `hermes model` offer no effort for them; `/reasoning` still lists its levels, which have no effect there. Through this plugin they get the same instruction as every model, to act only through Hermes' tools, and the plugin neither shows nor approves agy-native actions, agy's own subagents included. For an orchestrator-and-executors setup, let Hermes delegate: run the parent on an Orchestrator model and route children to models that take an effort, for example:

```yaml
delegation:
  max_spawn_depth: 2            # children may delegate once more
  backend: model_map
  backends:
    model_map:
      options:
        - name: deep
          description: Careful work; hard debugging and design.
          provider: agy-cli
          model: gemini-4-neon
          reasoning_effort: high
      default: deep
```

## Quota and account status

In Hermes Desktop, open the model selector in a new chat. Next to **Antigravity (agy CLI)**, the percentage and mini bar show the **Gemini weekly limit remaining**, even if you choose a Claude model. Hover or click for the used and remaining percentages and the reset time, when available. In an active Antigravity chat, Hermes can hide the indicator; open the selector in a new chat to check it. A missing Gemini weekly limit never falls back to a different quota.

The current Hermes persistent display also shows just this limit in `/usage` and `/status`. For the weekly and 5-hour limits for both Gemini and Claude/GPT, run `agy usage` or `hermes usage --provider agy-cli --json`. These are separate limits, not shares of one allowance. The plugin reads `agy usage --json` (agy 1.5.22 or later) on demand, without background polling or model inference.

## Hermes tools, forms and streaming

The prompt asks agy to use only the offered Hermes tools through Hermes' `<tool_call>` bridge, and Hermes dispatches complete calls after validating their names and arguments. Each turn also carries a random nonce that every call must repeat inside its arguments; calls without it are dropped, so tool markup the model merely quotes from a page, a file or a tool result is never dispatched. The nonce is stripped before Hermes runs the tool. Direct ACP file and permission requests are refused; other agy-native behavior outside that bridge is unchanged. Enable Hermes' `clarify` tool when you want agy to ask questions through the native CLI/TUI form instead of printing a text menu.

Streaming is real streaming on Hermes versions with the `process://` external-process marker: ordinary answer text and provider-supplied client-visible reasoning summaries arrive during the turn, subject to Hermes' `/reasoning show|hide` display control. Private chain-of-thought is neither requested nor inferred. Tool-call markup is held back until Hermes can validate and dispatch complete offered calls. When that confirmed streaming seam is absent, registration falls back to legacy `acp://agy` and buffered responses. The plugin passes through the provider events agy sends; it does not promise richer UI behavior than those events contain.

## Environment variables (optional)

| Variable | Purpose |
|---|---|
| `HERMES_AGY_ACP_COMMAND` / `AGY_CLI_PATH` | Path to the `agy` binary |
| `HERMES_AGY_ACP_ARGS` | Replaces the argv tail (default `acp`) |
| `HERMES_AGY_ACP_MAX_PROMPT_BYTES` | Largest prompt sent as one message (default `160000`) |
| `HERMES_AGY_ACP_REUSE` | Set to `0`, `false`, `no` or `off` to disable scoped ACP session continuation (default on) |
| `HERMES_AGY_ACP_IDLE_SECONDS` | How long a parked session waits for the next tool round before it is closed (default `1800`) |
| `HERMES_AGY_ACP_TIMING` | Set to `1` to log numeric per-phase metrics (spawn, setup, reuse flag, bytes/parts, ACK and prompt durations, turn total) |

Set them where the Hermes backend runs (its `.env` or service environment). A shell export reaches only a Hermes process started from that shell.

## Behavior

- The agy child gets the real `HOME`, because agy finds its login through it (Windows Credential Manager, the Linux keyring or its config directory). Hermes provider and tool secrets are stripped from its environment, and `AGY_CLI_DISABLE_AUTO_UPDATE=true` stops self-updates mid-request.
- Each session's ACP `mode` is pinned to `default` (ask before edits and commands) whenever agy offers it, so a session never inherits `accept-edits` from your agy settings. agy has no tools-off mode, so this pin, refusing direct ACP file and permission requests, and the prompt instruction together keep native agy tools behind Hermes' approvals.
- `--dangerously-skip-permissions` is stripped from the ACP arguments if it appears there (for example via `HERMES_AGY_ACP_ARGS`): it auto-approves native agy tools and would bypass Hermes' approvals entirely.
- Hermes tools travel as `<tool_call>` blocks. Inside these tags the plugin asks agy for `function.arguments` as a JSON object to avoid double escaping and retries. Untagged calls still require a JSON string. For `execute_code`, the plugin suggests a separate `print()` for blank lines. Direct ACP file and permission requests are refused, so approvals belong to Hermes.
- Reply text that talks about the model's own output rules (a leaked thought such as "Empty! Wait — make sure I don't output extra prose after `<tool_call>`") goes to the reasoning channel instead of the chat message, and the tool call still parses. Real preambles ("I'll read the file first.") stay visible.
- Within one Hermes conversation, a completed tool-call round can keep its `agy acp` child and ACP session parked for up to 30 minutes (`HERMES_AGY_ACP_IDLE_SECONDS`), so a long build or test between rounds does not cost a fresh session: Hermes runs a foreground command for up to 600 s, and an expired session costs the next round a full resend, often in parts. The next round continues it only when Hermes supplies the same opaque conversation scope and the model, effort, tool schemas, prior transcript digest and tool-call ids all match; a call id the model reuses from an earlier round is renamed to `<id>_d<n>` before Hermes sees it, the same rename Hermes would apply, so the ids still match; then the wire prompt carries only the new labelled tool results and a fresh nonce. Any mismatch, context compression, changed model/effort/tools, dead child, interrupted stream, timeout, cancellation or malformed/unusable transcript falls back to a fresh session and full resend. The plugin never keeps message contents in the parked channel, only the boundary digest and call ids. This continuation is on by default; `HERMES_AGY_ACP_REUSE=0` (or `false`/`no`/`off`) disables it.
- On finish, timeout or interrupt the plugin stops agy and every helper it started: `taskkill /T /F` on Windows, the process group (`SIGTERM`, then `SIGKILL`) on Linux and macOS.
- Hermes receives the token usage agy reports for each prompt.
- agy keeps only the first ~191 KB of a single prompt and replaces the rest with `<truncated N bytes>`, which drops the newest messages of a long conversation. Prompts over 160 KB therefore go out as consecutive messages in the same agy session: each early part asks the model to reply `ACK`, and the last part asks it to answer the whole request. Each extra part costs one short model call; reported prompt tokens come from the final part (the real context size) while output and reasoning tokens are summed across parts. The prompt tokens of the `ACK` parts are left out of Hermes' usage, so the plugin logs them (`ACK part(s) used N prompt tokens`) to keep a resend's real cost visible. The truncation applies to the whole prompt, so several text blocks or embedded `resource` blocks in one message do not avoid it (checked against agy 1.5.32).
- agy's `inputTokens` counts only the uncached part of the prompt, so the plugin reports `inputTokens + cachedReadTokens + cachedWriteTokens` as Hermes' prompt tokens; otherwise Hermes would under-read the context and compress late.

## Name

The community `antigravity-acp-provider` plugin owns the names `agy`, `agy-acp`, `antigravity` and `antigravity-acp`. This plugin registers `agy-cli` with no aliases, so both can coexist.

## Development

The tests drive the client against a scripted ACP agent (`tests/fake_agy.py`), so they need no agy login. They need Hermes' source on the import path:

```bash
git clone --depth 1 https://github.com/NousResearch/hermes-agent /tmp/hermes-src
python3 -m venv /tmp/venv && /tmp/venv/bin/pip install -e /tmp/hermes-src
HERMES_AGENT_SRC=/tmp/hermes-src /tmp/venv/bin/python -m unittest discover -s tests -v
hermes plugins validate .
```

## License

MIT
