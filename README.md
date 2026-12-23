<p align="center">
  <img src="assets/logo.png" alt="Hermes Antigravity CLI plugin" width="320">
</p>

# agy-cli: Antigravity as a Hermes model provider

A [Hermes Agent](https://github.com/NousResearch/hermes-agent) model-provider plugin that runs Google Antigravity through its CLI. Hermes talks to `agy acp` over the Agent Client Protocol on stdin/stdout. The CLI's own login (`agy login`) supplies the account, so you need no API key.

Works on Windows, Linux and macOS. Requires Hermes 0.22.6 or later.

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

The plugin loads the models your account advertises in `session/new` automatically (no hardcoded model list) and keeps Gemini models first while preserving `agy`'s order within each group.

Hermes' reasoning effort (`--reasoning`, `agent.reasoning_effort`, `/reasoning low|medium|high|xhigh|max`) becomes agy's `thought_level` (`minimal` maps to `low`; `max` passes through when offered and clamps to `xhigh` otherwise). The combined ids from `agy models`, such as `gemini-4-neon-low`, also work; the suffix sets the effort. Effort is independent of transcript display: `/reasoning show` and `/reasoning hide` only control whether Hermes shows the client-visible reasoning summaries agy streams; they do not change `thought_level`.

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

The prompt asks agy to use only the offered Hermes tools through Hermes' `<tool_call>` bridge, and Hermes dispatches complete calls after validating their names and arguments. Each turn also carries a random nonce that every call must repeat inside its arguments; calls without it are dropped, so tool markup the model merely quotes from a page, a file or a tool result is never dispatched. The nonce is stripped before Hermes runs the tool. A complete call that ends with the wrong closing tag (such as `</invoke>`) or a stray bracket, or that leaves line breaks unescaped in its text, still runs; one cut short does not. Direct ACP file and permission requests are refused; other agy-native behavior outside that bridge is unchanged, but the bridge agent and first-turn guidance forbid native agy tools (`manage_task` included). When the model calls an offered Hermes tool on agy's own function channel instead, agy rejects it as an unknown tool; the plugin takes that call, stops agy before it asks the model again, and Hermes runs it as usual. Such a call may lack the nonce, because quoted text cannot arrive as a function call; one with another turn's nonce, or from another agy session, is not taken. If agy still runs a native tool, the plugin logs a warning and the next continued round tells the model once, since each native call costs agy an extra model call Hermes never sees. The first-turn guidance also asks the model to batch independent reads and searches, read line ranges, search before reading a guessed path, run long builds and tests in the background, and script mechanical multi-file edits. Enable Hermes' `clarify` tool when you want agy to ask questions through the native CLI/TUI form instead of printing a text menu.

**Native tools over MCP (opt-in).** With `HERMES_AGY_ACP_MCP_TOOLS=1` the plugin offers Hermes' tools to agy as native tools (`mcp_hermes_<tool>`) through an MCP server of its own, instead of as `<tool_call>` text. Hermes still runs every call, with its own approvals: agy only gets a note that the call is queued, the plugin then ends agy's turn (waiting up to `5s` while an announced call is still in flight), and the real results go in the next message labeled with each call's arguments. (agy waits for each call before starting the next and gives up after 3 minutes, so it cannot wait for Hermes itself.) The server listens on `127.0.0.1` only, for as long as its session lives, requests `forceAllToolsEager: true`, and answers only requests that carry a random token agy gets over stdin. In this mode `<tool_call>` text never runs, and `agent_thought_chunk` updates are suppressed once a tool call has been queued. A conversation already under way keeps the mode it started with when you turn the option on. It needs isolation on and an agy with MCP over HTTP (checked with 1.6.1). The text bridge stays in use when agy cannot take the tools, or when they are more than it accepts: it silently drops tools past a total size, so the plugin stops at 80 tools or 50,000 characters of schemas. Names agy would drop (over 64 characters with the prefix) are shortened for agy only, and the turn-1 header lists the alias map.

Streaming is real streaming on Hermes versions with the `process://` external-process marker: ordinary answer text and provider-supplied client-visible reasoning summaries arrive during the turn, subject to Hermes' `/reasoning show|hide` display control. Private chain-of-thought is neither requested nor inferred. Tool-call markup is held back until Hermes can validate and dispatch complete offered calls. When that confirmed streaming seam is absent, registration falls back to legacy `acp://agy` and buffered responses. The plugin passes through the provider events agy sends; it does not promise richer UI behavior than those events contain.

## Environment variables (optional)

| Variable | Purpose |
|---|---|
| `HERMES_AGY_ACP_COMMAND` / `AGY_CLI_PATH` | Path to the `agy` binary |
| `HERMES_AGY_ACP_ARGS` | Replaces the argv tail (default `acp`) |
| `HERMES_AGY_ACP_MAX_PROMPT_BYTES` | Largest prompt sent as one message (default `180000`) |
| `AGY_CLI_AUTO_COMPACT_OVERRIDE` | Context auto-compaction threshold passed to `agy acp` (default `95%` in the child environment) |
| `HERMES_AGY_ACP_REUSE` | Set to `0`, `false`, `no` or `off` to disable scoped ACP session continuation, in-process and cross-process (default on) |
| `HERMES_AGY_ACP_IDLE_SECONDS` | How long a parked session waits between rounds or user turns before its agy process is closed (default `1800`) |
| `HERMES_AGY_ACP_RETAIN_SECONDS` | How long a parked conversation stays on disk, resumable, after its last round (default `86400`, 24 hours; max 30 days). `0`: no longer than the idle time (see *Privacy* below for when files go) |
| `HERMES_AGY_ACP_MCP_TOOLS` | Set to `1`, `true`, `yes` or `on` to offer Hermes' tools to agy over MCP instead of as text (default off; see above) |
| `HERMES_AGY_ACP_MAX_TOOL_CALLS` | Most tool calls one reply may run (default `20`, max `500`). Extra calls are dropped and the next prompt tells the model how many were cut |
| `HERMES_AGY_ACP_ISOLATE` | Set to `0`, `false`, `no` or `off` to disable private `--gemini-dir`, `--agent`, `--sandbox` and empty workspace isolation (default on) |
| `HERMES_AGY_ACP_KEEP_HISTORY` | Set to `1`, `true`, `yes` or `on` to keep isolated ACP conversation files on disk after a session closes (default off) |
| `HERMES_AGY_ACP_TIMING` | Set to `1` to log numeric per-phase metrics (spawn, setup, reuse flag, bytes/parts, ACK and prompt durations, turn total) |

Set them where the Hermes backend runs (its `.env` or service environment). A shell export reaches only a Hermes process started from that shell.

## Behavior

- The agy child gets the real `HOME` (for keyring login), with Hermes provider and tool secrets scrubbed, `AGY_CLI_DISABLE_AUTO_UPDATE=true`, and `AGY_CLI_AUTO_COMPACT_OVERRIDE` defaulting to `95%`. When a daemon `PATH` omits `~/.local/bin`, the plugin falls back to `~/.local/bin/agy`.
- By default (`HERMES_AGY_ACP_ISOLATE` on), `agy acp` runs isolated under `$HERMES_HOME/cache/agy-cli/`: private `--gemini-dir`, `--app-data-dir antigravity-hermes`, `--cli_dir_name hermes-acp`, `--agent hermes-bridge` (or `hermes-bridge-mcp`, both with `tools: []` and `excludeDefaultComponents: true`), `--sandbox`, `--include-default-customizations=false`, `--disable-telemetry`, empty `mcp_config.json`, strict `settings.json` (`toolPermission: strict`, `allowNonWorkspaceAccess: false`, empty allow-list, explicit `permissions.deny` rules for `read_file(*)`, `write_file(*)`, `command(*)`, `read_url(*)`, `execute_url(*)`, and `download_url(*)` without any `mcp(*)` rule so MCP permission requests still reach the handshake, `useG1Credits: false`), and an empty workspace `cwd` (Hermes' real workspace is noted in the prompt preamble). This strips personal `~/.gemini/` skills, rules, native tools and MCP servers from every request, cutting session-start overhead by ~14k tokens. The bridge also instructs agy to ignore Antigravity IDE formatting rules (such as `file://` markdown links or Antigravity artifacts) and follow Hermes formatting instead. If an older `agy` rejects the auto-injected optional flags as unknown/unsupported, the plugin retries once without them and keeps that fallback session one-shot (never parked). If you pass your own `--gemini-dir`, the plugin leaves your directory untouched.
- Each session's ACP `mode` is pinned to `default` whenever agy offers it, `--dangerously-skip-permissions` is stripped from ACP arguments, and direct ACP file and permission requests are refused so approvals belong to Hermes.
- Hermes tools travel as `<tool_call>` blocks parsed with a JSON decoder (`raw_decode`), so tool arguments containing literal closing tags or nested braces survive intact and ordinary prose or reasoning mentioning `<tool_call>` is not truncated. Inside these tags the plugin asks agy for `function.arguments` as a JSON object to avoid double escaping and retries. Untagged calls still require a JSON string. For `execute_code`, the plugin suggests a separate `print()` for blank lines.
- Images (`data:` URLs and SSRF-checked `http(s)://` URLs up to 5 MiB) are forwarded as ACP `image` content blocks (`supports_vision: true` across all advertised families). Audio (`input_audio`/`audio`, up to 10 MiB each / 20 MiB per turn, max 5) and PDF documents (`file`, up to 10 MiB each / 20 MiB per turn, max 5) are forwarded as ACP `audio` and `resource` blocks when agy advertises `promptCapabilities.audio` / `promptCapabilities.embeddedContext` (`agy 1.5.27+`), and skipped with a warning otherwise.
- Leading reply text that leaks output-rule self-talk (such as "Empty! Wait — make sure I don't output extra prose after `<tool_call>`") routes to reasoning instead of chat content. Normal preambles and technical replies mentioning `tool_calls` or `system prompt` stay visible.
- When agy does not stop after its tool calls and writes the next round itself (the prompt that would follow, made-up tool results, more calls and an answer), the plugin cancels the reply there and drops everything after the last real call. The calls before it still run, and the next round starts a fresh agy session. Nothing of the made-up round reaches the chat or the history.
- Within one Hermes conversation, a completed tool round or non-empty final text reply keeps its `agy acp` child and ACP session parked for up to 30 minutes (`HERMES_AGY_ACP_IDLE_SECONDS`). After that, or when more than four conversations are parked, the child stops but the conversation can still be resumed for 24 hours (`HERMES_AGY_ACP_RETAIN_SECONDS`, see below). The next tool round, mid-turn steering message or follow-up user turn reuses that session when the conversation scope, model, effort, tool schemas, prior transcript digest and (for tool rounds) tool-call ids all match, sending only the new messages and a compact header with a fresh nonce. Reused call ids are renamed to `<id>_d<n>` first so Hermes' transcript matches the digest, and a `tool_call` that batches several deferred tools is split into one call per tool, as Hermes itself would do after the turn. A reply that lost some calls the model itself wrote still parks, and the next prompt tells agy once what did not run. That covers the cap, and dropped markup that carries one of the session's nonces: a malformed block, unfinished markup, an unoffered tool, bad JSON or an earlier turn's nonce. A reply whose calls were all discarded that way, with no text, is retried once in the same session, within what is left of the request's timeout, instead of returning empty. Dropped markup without any nonce of the session may be quoted from a page, file or tool result: it is never mentioned or retried, and the session is not parked. Any mismatch, compaction, changed model/effort/tools, dead child, timeout or empty reply falls back to a fresh session and full resend; each such miss is logged as `reuse miss (<reason>)` or `not parking the agy session (<reason>)`. A full resend labels each replayed tool result with a compact summary of its call's arguments (bulk fields such as file contents or patch hunks reduced to their length, newest results first within a 48,000-character budget), since the fresh session never saw those calls; continued rounds keep the short label (except for `tool_call` results, whose split parts carry ids agy never saw, and in MCP mode, where tool results keep argument labels). The parked channel keeps no message contents: only the boundary digest, short per-message hashes that name the first changed message on a miss, call ids, the session's earlier nonces and that one-line notice.
- Interrupting a reply does not lose the session: the plugin sends `session/cancel` instead of killing agy, and the next round continues the same conversation with only the new messages. If agy does not stop within 2 seconds, or the interrupt comes while agy is still starting or taking the earlier parts of a long prompt, the next round starts a fresh session.
- All agy processes share one login. A starting agy may renew it and write it back to the OS keychain, so the plugin starts them one at a time (across Hermes processes too, through `~/.hermes/cache/agy-cli/startup.lock`), and an agy that must stop while it signs in gets up to 5 seconds to finish (the interrupt itself does not wait for that; an agy that has not finished 10 seconds after its start is taken for hung and stopped at once). Killing one at that point can leave you signed out; `agy login` fixes it.
- Parking survives the Hermes process. agy persists each conversation on disk and can resume it, so parking also writes a small record under `$HERMES_HOME/cache/agy-cli/parked-sessions/` (session id, boundary digest and per-message hashes, call ids, nonces, fork points, spawn identity, writer pid, timestamp — no message contents), and a client shutdown, an idle expiry or a pool eviction leaves the parked session's record and conversation in place, marked as released. A later Hermes process serving the same conversation — or a later client in the same process once the client that parked it has closed (Hermes rebuilds clients when it evicts an agent) — claims the record — only when no live client still holds the session, the record is younger than `HERMES_AGY_ACP_RETAIN_SECONDS` (or the idle time, if longer), the spawn identity (command, sanitized arguments, isolation switch) matches, and the transcript still verifies against the record's digest — then resumes the conversation with `session/resume` (`session/load`, which replays it, on an agy without that) and sends only the delta, exactly like an in-process hit. On a reuse miss, when agy advertises `sessionCapabilities.fork` (`agy 1.5.23+`/`1.5.28+`), the plugin also tries `session/fork` (end-of-session branches across scopes and per-turn `messageId` rewind forks via `_meta.jetbrains.air.fork`) without mutating or deleting the source session record, falling back to a fresh session if unsupported or if forking fails. A resumed session comes back at agy's default model/thought_level/mode, so setup (model selection, effort, the fail-closed `default` mode pin) is re-applied before the delta prompt. A record a live client still holds is left in place. Any other failure along the way — corrupt or expired record, a changed transcript, a session agy no longer knows — drops the record (discarding the managed conversation, as an idle expiry would) and falls back to a fresh session and full resend; adoption never fails a turn. `HERMES_AGY_ACP_REUSE=0` disables records and adoption too. What adoption does not remove is the `initialize` and resume round trips themselves (measured with `session/load` ≈2.2 s end to end, close to `session/new`): the saving is the avoided transcript resend — 570 bytes instead of 44,495 for a minimal two-message conversation, and proportionally larger for long transcripts that would otherwise be resent (and possibly split into ACK parts) by every new process. Whenever a session parks, expired records no live client holds are swept with their conversations, and so are conversations left behind by a Hermes process that died or by a record that was replaced.
- **Privacy:** agy's conversation files hold the full transcript, tool results included. They stay under `$HERMES_HOME/cache/agy-cli/` until the retention time ends and another session parks, since that is when old ones are deleted. With `HERMES_AGY_ACP_RETAIN_SECONDS=0` they go when the idle time ends, or, if Hermes closes the client before that (on exit, for example), the first time a session parks after it. To keep nothing after each reply, set `HERMES_AGY_ACP_REUSE=0`; every round then sends the full transcript again, and conversations kept earlier go at the first round after their retention time.
- When a session closes for good (retention over, a failed continuation, or a one-shot turn), the plugin sends `session/close`, stops agy and every helper it started (`taskkill /T /F` on Windows, process group `SIGTERM`/`SIGKILL` on Linux and macOS), deletes that session's isolated conversation/brain/annotation/summary files (unless `HERMES_AGY_ACP_KEEP_HISTORY=1`), and prunes isolated `acp-server-*.log` files to the newest 20. A parked session that can still be resumed is the exception: its agy child stops, but the record and conversation stay (above).
- Live model discovery (`discover_models`/`fetch_models`, 300 s single-flight TTL, cleared by `/model --refresh`) and positive `setup_status` checks (60 s TTL) are cached in-process. `default_aux_model` defaults to `gemini-4-hydrogen` with `ambient_credentials: true`, and `hermes auth status agy-cli` reports real CLI login state and quota.
- Hermes receives the token usage agy reports for each prompt, and caches the live context window `size` reported in `usage_update` per model/HOME (cleared on `/model --refresh` / `invalidate_catalog_cache()`, falling back to static limits otherwise). When agy calls the model several times inside one prompt, the prompt tokens are those of the last call (the real context size), not the sum. Also, `classify_api_error` maps cancellation, overflow, auth and retryable/non-retryable quota errors (`non_retryable_quota_exceeded`, `third-party quota reached`, `out of ai credits`, `quota reached`, `5-hour usage limit`, attaching cached reset timestamps when available).
- agy keeps only the first ~191 KB of a single prompt and replaces the rest with `<truncated N bytes>`, which drops the newest messages of a long conversation. Prompts over 180 KB therefore go out as consecutive messages in the same agy session: each early part asks the model to reply `ACK n`, and the last part asks it to answer the whole request. The `ACK` parts run at `thought_level` low whatever effort is configured, and the configured level (or the session default) is restored for the last part. Each early part must be answered with exactly its own `ACK n` (`ACK 1` does not match `ACK 10`); a missed part is resent once, and a second miss stops the request with an error instead of answering with the middle of it missing. Each extra part costs one short model call; reported prompt tokens are the final part's whole prompt (the real context size), while output and reasoning tokens are summed across parts. What the `ACK` parts used goes to the log only (`ACK prompt(s) used N prompt tokens`). The truncation applies to the whole prompt, so several text blocks or embedded `resource` blocks in one message do not avoid it (checked against agy 1.5.32). Because 1M-context conversations can grow large before default compaction fires, routing `auxiliary.background_review` to a lightweight model (and setting a lower `compression.threshold` if desired) avoids large multi-part ACK resends in background review forks.
- agy's `inputTokens` counts only the uncached part of the prompt, so the plugin reports `inputTokens + cachedReadTokens + cachedWriteTokens` as Hermes' prompt tokens; otherwise Hermes would under-read the context and compress late.

## Disclosure

What this plugin does, so you can decide before installing:

- It spawns `agy acp` as a long-lived child process of Hermes. Between turns of one conversation the process and its ACP session stay parked for up to 30 minutes (`HERMES_AGY_ACP_IDLE_SECONDS`) so the next turn can reuse them instead of resending the transcript.
- Prompts, conversation context and tool results are sent to Google through `agy`, and usage counts against the Antigravity/Gemini subscription of the account `agy` is signed in to.
- The plugin never reads, copies or stores agy's credential or token files. Authentication is agy's own CLI login (`agy login`); the plugin holds no API key and no OAuth token.
- The agy child runs with your real `HOME`, because that is where agy keeps its login, with Hermes provider and tool secrets scrubbed from the child's environment.
- agy-native tools and direct ACP file and permission requests are refused. Tool work goes only through Hermes' own approval-gated tools: via the nonce-tagged `<tool_call>` bridge described above, or, with the opt-in `HERMES_AGY_ACP_MCP_TOOLS=1`, via a small MCP server the plugin itself runs for that session — it listens on `127.0.0.1` only, answers only requests carrying a random per-session token, and Hermes still executes and approves every call.
- The plugin has no telemetry of its own and makes no network calls of its own; all traffic is agy's.
- Google restricts third-party use of personal Antigravity accounts under the Antigravity terms. Check your account's terms before using this plugin.
- This plugin is not affiliated with or endorsed by Google.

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
