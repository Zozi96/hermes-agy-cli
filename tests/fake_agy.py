"""Scripted stand-in for ``agy acp`` used by the tests (stdlib only, any OS).

Speaks the slice of ACP the plugin uses and reports what it saw, so tests can assert on it:
the reply text is ``STATE <json>`` with the selected model, thought_level and whether
``OPENAI_API_KEY`` leaked into the child. A prompt containing ``CALL_TOOL`` answers with a
Hermes ``<tool_call>`` block. With ``FAKE_AGY_CHILD_PIDFILE`` set it starts a long-lived helper
Process (like agy's own helpers) and writes its pid there; ``FAKE_AGY_HANG=1`` makes
``session/prompt`` never answer. ``FAKE_AGY_PROMPT_LOG`` appends every prompt text to that file
(one JSON string per line); ``FAKE_AGY_MAX_BYTES`` cuts longer prompts the way agy does.
``FAKE_AGY_MODE_VALUES`` sets the offered session modes (empty: no mode option) and
``FAKE_AGY_MODE_PIN=fail|ignore`` makes the mode change error out or be silently ignored.
``FAKE_AGY_SESSION_STORE`` names a JSON file used as the on-disk session store (like agy's
own conversation persistence): ``session/new`` registers the session there and
``session/resume`` or ``session/load`` resumes a registered one from any later fake process, at
default model/thought_level/mode like real agy; an unknown id (or ``FAKE_AGY_LOAD_FAIL=1``) fails
with -32002. ``FAKE_AGY_NO_RESUME=1`` does not advertise ``session/resume`` (an older agy) and
``FAKE_AGY_NO_RESUME=fail`` advertises it but fails it. ``FAKE_AGY_METHOD_LOG`` appends every method.
A prompt containing ``WAIT_CANCEL`` streams a first piece and then answers only ``session/cancel``
(``IGNORE_CANCEL``: not even that).
``RUN_ON`` calls a tool and then writes the next round itself (its prompt, a made-up tool result, a call
and an answer); it stops at ``session/cancel`` right after the made-up prompt starts (``SLOW_CANCEL``:
half a second later), or writes it all with ``IGNORE_CANCEL``. ``SAME_LINE`` starts that prompt right
behind the call and ``BROKEN_CALL`` breaks the call's JSON. ``SHOWN_ROUND`` only shows such a round, as a fenced example.
With an HTTP MCP server in ``session/new`` it connects like real agy (``FAKE_AGY_NO_MCP=1``: does not
advertise the capability and refuses such a server). ``MCP_CALLS`` then calls two of its tools, one after the other and each
after a permission request, and waits for the cancel; ``MCP_FOREIGN`` asks permission for another tool.
``FAKE_AGY_MCP_LOG`` appends what the server and the permission requests answered.
``FAKE_AGY_ACK_MISSES=N`` answers the first N ACK prompts of part ``FAKE_AGY_ACK_MISS_PART``
(default 1) with ``FAKE_AGY_ACK_WRONG`` (default ``ACK 10``) instead of the expected ACK, and
``FAKE_AGY_LEVEL_LOG`` appends ``{"ack", "thought_level"}`` for every prompt to that file.
``FAKE_AGY_SIGN_IN_SECONDS`` is how long the first session request takes, like agy's own sign-in;
``FAKE_AGY_START_LOG`` appends ``start <pid>`` and, once that is over, ``signed-in <pid>``.
``MISROUTED`` calls a Hermes tool twice on agy's own function channel, which rejects both, and waits for
the cancel; a cancel between the two loses the second. ``WITH_TEXT`` and ``TEXT_NO_NONCE`` also write the first
call as text, ``WITHOUT_NONCE`` and ``NO_ARGUMENTS`` leave those out, ``SENT_TWICE`` repeats each update,
``NATIVE_TOO`` runs manage_task first and ``SECOND_STEP`` makes the calls again before it sees the cancel,
opening with a thought or, with ``USAGE_FIRST``, with its usage.
Calls Hermes must not take, retried as text without waiting: ``UNOFFERED``, ``ALREADY_RAN``, ``OTHER_ERROR``,
``OLD_NONCE`` and ``OTHER_SESSION``.
``BATCHED_CALL`` calls ``skills_list`` and, in one ``tool_call``, three deferred tools.
``FAKE_AGY_LOAD_REPLAY=1`` replays a native ``tool_call`` update while answering ``session/load``.
"""

import json
import os
import re
import subprocess
import sys
import threading
import time
import urllib.request

_raw_levels = os.environ.get("FAKE_AGY_THOUGHT_LEVELS", "low,medium,high,xhigh")
state = {"model": "gemini-4-neon", "thought_level": "high", "prompts": 0,
         "mode": os.environ.get("FAKE_AGY_MODE", "default"),
         "levels": [v.strip() for v in _raw_levels.split(",") if v.strip()], "failed_thought_level": 0}


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def update(kind, text):
    body = {"sessionUpdate": kind, "content": {"type": "text", "text": text}}
    if os.environ.get("FAKE_AGY_FORK") == "1" and kind == "agent_message_chunk":
        body["messageId"] = f"msg_{state['prompts']}"
    send({"jsonrpc": "2.0", "method": "session/update",
          "params": {"sessionId": state.get("session_id", "s1"), "update": body}})


def usage_update(used, turn_usage=None):
    size = int(os.environ.get("FAKE_AGY_USAGE_SIZE") or 1048576)
    body = {"sessionUpdate": "usage_update", "used": used, "size": size}
    if turn_usage is not None:
        body["_meta"] = {"antigravity": {"turnUsage": turn_usage}}
    send({"jsonrpc": "2.0", "method": "session/update",
          "params": {"sessionId": state.get("session_id", "s1"), "update": body}})


def _store_path():
    return os.environ.get("FAKE_AGY_SESSION_STORE", "").strip()


def _store_load():
    path = _store_path()
    if not path:
        return {}
    try:
        with open(path, encoding="utf-8") as fh:
            data = json.load(fh)
        return data if isinstance(data, dict) else {}
    except (OSError, ValueError):
        return {}


def _store_put(sid, entry):
    path = _store_path()
    if not path:
        return
    data = _store_load()
    data[sid] = entry
    tmp = path + ".tmp"
    with open(tmp, "w", encoding="utf-8") as fh:
        json.dump(data, fh)
    os.replace(tmp, path)


def result(mid, usage=None, stop="end_turn"):
    # Like real agy: the context is 100 tokens per prompt so far, and ``inputTokens`` counts only
    # its uncached part, so input + cachedRead + output = totalTokens.
    turn = max(1, state["prompts"])
    cached = 40 if turn == 1 else 100 * (turn - 1)
    default_usage = {
        "inputTokens": 100 * turn - cached, "outputTokens": 7,
        "cachedReadTokens": cached,
        "cachedWriteTokens": 0, "thoughtTokens": 3, "totalTokens": 100 * turn + 7,
    }
    send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": stop, "usage": usage or default_usage}})


def error(mid, message):
    send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32001, "message": message}})


def request(method, params, request_id):
    send({"jsonrpc": "2.0", "id": request_id, "method": method, "params": params})
    for line in sys.stdin:
        msg = json.loads(line)
        if msg.get("id") == request_id:
            return msg
    return {}


def start_log(event):
    if os.environ.get("FAKE_AGY_START_LOG"):
        with open(os.environ["FAKE_AGY_START_LOG"], "a", encoding="utf-8") as fh:
            fh.write(f"{event} {os.getpid()}\n")


def sign_in():
    if not state.get("signed_in"):
        state["signed_in"] = True
        time.sleep(float(os.environ.get("FAKE_AGY_SIGN_IN_SECONDS") or 0))
        start_log("signed-in")


mcp = {}


def mcp_post(method, params=None, notification=False):
    body = {"jsonrpc": "2.0", "method": method, "params": params or {}}
    if not notification:
        body["id"] = 7
    headers = {"Content-Type": "application/json", **{h["name"]: h["value"] for h in mcp["headers"]}}
    call = urllib.request.Request(mcp["url"], json.dumps(body).encode(), headers)
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}))
    with opener.open(call, timeout=10) as reply:
        raw = reply.read()
    return json.loads(raw).get("result") if raw else None


def mcp_connect(params):
    servers = params.get("mcpServers") or []
    mcp.clear()
    if servers:
        mcp.update(servers[0])
        mcp_post("initialize", {"protocolVersion": "2025-06-18"})
        mcp_post("notifications/initialized", notification=True)
        mcp["tools"] = [tool["name"] for tool in mcp_post("tools/list")["tools"]]
        force_eager = (servers[0].get("_meta") or {}).get("antigravity", {}).get("forceAllToolsEager")
        mcp_log({"tools": mcp["tools"], "eager": params["_meta"]["antigravity"]["eagerMcpServers"],
                 "force_eager": force_eager})


def mcp_log(entry):
    if os.environ.get("FAKE_AGY_MCP_LOG"):
        with open(os.environ["FAKE_AGY_MCP_LOG"], "a", encoding="utf-8") as fh:
            fh.write(json.dumps(entry) + "\n")


def ask_permission(name, request_id):
    choices = [{"optionId": "always", "kind": "allow_always"}, {"optionId": "allow", "kind": "allow_once"},
               {"optionId": "deny", "kind": "reject_once"}]
    reply = request("session/request_permission", {"toolCall": {"name": name, "toolCallId": name}, "options": choices},
                    request_id)
    outcome = (reply.get("result") or {}).get("outcome") or {}
    mcp_log({"permission": name, "outcome": outcome.get("optionId") or outcome.get("outcome")})
    return outcome.get("optionId") == "allow"


def options():
    levels = [{"id": "thought_level", "category": "thought_level", "type": "select",
               "currentValue": state["thought_level"], "options": [{"value": v, "name": v} for v in state["levels"]]}]
    # FAKE_AGY_MODE_VALUES overrides the offered modes (comma list; empty string offers no mode option).
    modes = os.environ.get("FAKE_AGY_MODE_VALUES", "default,accept-edits,plan")
    mode = [{"id": "mode", "category": "mode", "type": "select", "currentValue": state["mode"],
             "options": [{"value": v, "name": v} for v in modes.split(",") if v]}] if modes else []
    return [
        {"id": "model", "category": "model", "type": "select", "currentValue": state["model"],
         "options": [{"value": v, "name": v} for v in ("gemini-4-neon", "gemini-4-carbon", "claude-opus-5-5")]},
        *(levels if state["levels"] else []),  # the Orchestrator models offer no thought_level at all
        *mode,
    ]


current_nonce = ""
previous_nonce = ""


def tool_call(name, arguments, call_id="call_1", include_nonce=True):
    if include_nonce and current_nonce:
        arguments = {**arguments, "_agy_nonce": current_nonce}
    return {"id": call_id, "type": "function",
            "function": {"name": name, "arguments": json.dumps(arguments, separators=(",", ":"))}}


def broken_block(text):
    """An unclosed call: the model's own when the prompt says AUTHORED (it carries the nonce), else quoted."""
    if "AUTHORED" in text and current_nonce:
        return '{"id":"broken","function":{"name":"skills_list","arguments":"{\\"_agy_nonce\\":\\"' + current_nonce + '\\"'
    return '{"id":"broken"'


def xml_call(call):
    return f"<tool_call>{json.dumps(call, separators=(',', ':'))}</tool_call>"


def clarify_questions():
    return [
        {"question": "Pick one", "choices": ["A", "B"]},
        {"question": "Pick many", "choices": ["B", "C", "D"], "multi_select": True},
        {"question": "Write text"},
    ]


pidfile = os.environ.get("FAKE_AGY_CHILD_PIDFILE")
if pidfile:
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(pidfile, "w", encoding="utf-8") as fh:
        fh.write(str(helper.pid))

start_log("start")
for line in sys.stdin:
    msg = json.loads(line)
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if os.environ.get("FAKE_AGY_METHOD_LOG"):
        with open(os.environ["FAKE_AGY_METHOD_LOG"], "a", encoding="utf-8") as fh:
            fh.write(f"{method}\n")
    if method.startswith("session/"):
        sign_in()
    if params.get("mcpServers") and os.environ.get("FAKE_AGY_NO_MCP") == "1":
        error(mid, "Invalid params: unsupported MCP server type http")
        continue
    if method == "initialize":
        capabilities = {"loadSession": True}
        if os.environ.get("FAKE_AGY_NO_RESUME") != "1":
            capabilities["sessionCapabilities"] = {"resume": {}}
        if os.environ.get("FAKE_AGY_FORK") == "1":
            capabilities.setdefault("sessionCapabilities", {})["fork"] = {}
        if os.environ.get("FAKE_AGY_NO_MCP") != "1":
            capabilities["mcpCapabilities"] = {"http": True}
        if os.environ.get("FAKE_AGY_AUDIO") == "1":
            capabilities["promptCapabilities"] = {"audio": True, "embeddedContext": True}
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": capabilities}})
    elif method == "session/new":
        fail_flag = os.environ.get("FAKE_AGY_FAIL_ON_FLAG", "").strip()
        if fail_flag and any(arg == fail_flag or arg.startswith(fail_flag + "=") for arg in sys.argv[1:]):
            error(mid, f"unsupported startup flag {fail_flag}")
            continue
        state["prompts"] = 0
        state["session_cwd"] = params.get("cwd", "")
        sid = os.environ.get("FAKE_AGY_SESSION_ID", "s1")
        state["session_id"] = sid
        _store_put(sid, {"prompts": 0})
        mcp_connect(params)
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": sid, "configOptions": options()}})
    elif method == "session/fork":
        src = str(params.get("sessionId") or "")
        store = _store_load()
        known = src in store if _store_path() else src == state.get("session_id", "s1")
        if os.environ.get("FAKE_AGY_FORK_FAIL") == "1" or not known:
            send({"jsonrpc": "2.0", "id": mid,
                  "error": {"code": -32602, "message": f"Cannot fork session: {src}"}})
            continue
        fork_log = os.environ.get("FAKE_AGY_FORK_LOG", "").strip()
        if fork_log:
            with open(fork_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps({
                    "fork_from": src,
                    "fork_meta": ((params.get("_meta") or {}).get("jetbrains") or {}).get("air", {}).get("fork"),
                    "mcp": bool(params.get("mcpServers")),
                }) + "\n")
        new_sid = f"{src}_fork_{len(store) + 1}"
        state["session_id"] = new_sid
        _store_put(new_sid, {"prompts": int((store.get(src) or {}).get("prompts") or 0), "forked_from": src})
        mcp_connect(params)
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": new_sid, "configOptions": options()}})
    elif method == "session/resume" and os.environ.get("FAKE_AGY_NO_RESUME"):
        error(mid, "Failed to read session; retry, or load it with session/load")
    elif method in ("session/load", "session/resume"):
        sid = str(params.get("sessionId") or "")
        known = sid in _store_load() if _store_path() else sid == state.get("session_id", "s1")
        if os.environ.get("FAKE_AGY_LOAD_FAIL") == "1" or not known:
            send({"jsonrpc": "2.0", "id": mid,
                  "error": {"code": -32002, "message": f"Session not found: {sid}"}})
            continue
        state["session_id"] = sid
        if os.environ.get("FAKE_AGY_LOAD_REPLAY") == "1" and method == "session/load":
            # ACP agents replay the loaded conversation as session/update notifications, earlier
            # rounds' native tool calls included.
            replayed = {"sessionUpdate": "tool_call", "toolCallId": "old_native", "title": "manage_task",
                        "kind": "other", "status": "completed"}
            send({"jsonrpc": "2.0", "method": "session/update",
                  "params": {"sessionId": sid, "update": replayed}})
        mcp_connect(params)
        # Like real agy, the resumed session is served at default model/thought_level/mode:
        # this process's state was never reconfigured.
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": sid, "configOptions": options()}})
    elif method == "session/close":
        close_log = os.environ.get("FAKE_AGY_CLOSE_LOG", "").strip()
        if close_log:
            with open(close_log, "a", encoding="utf-8") as fh:
                fh.write(json.dumps(params.get("sessionId", "")) + "\n")
        send({"jsonrpc": "2.0", "id": mid, "result": {}})
    elif method == "session/set_config_option":
        config_id, value = params["configId"], params["value"]
        if config_id == "thought_level" and value not in state["levels"]:
            state["failed_thought_level"] += 1
            error(mid, f"unknown thought_level {value}")
            continue
        if config_id == "mode" and os.environ.get("FAKE_AGY_MODE_PIN") == "fail":
            error(mid, "mode change refused")
            continue
        if config_id == "mode" and os.environ.get("FAKE_AGY_MODE_PIN") == "ignore":
            send({"jsonrpc": "2.0", "id": mid, "result": {"configOptions": options()}})
            continue
        state[config_id] = value
        if config_id == "model" and os.environ.get("FAKE_AGY_NO_HIGH_AFTER_MODEL") == "1":
            state["levels"] = ["low", "medium", "xhigh"]
            if state["thought_level"] == "high":
                state["thought_level"] = "medium"
        if config_id == "model" and os.environ.get("FAKE_AGY_NO_LEVELS_AFTER_MODEL") == "1":
            state["levels"] = []
        send({"jsonrpc": "2.0", "id": mid, "result": {"configOptions": options()}})
    elif method == "session/prompt":
        state["prompts"] += 1
        if _store_path():
            entry = _store_load().get(str(params.get("sessionId") or ""), {})
            entry["prompts"] = int(entry.get("prompts") or 0) + 1
            _store_put(str(params.get("sessionId") or ""), entry)
        prompt_items = params.get("prompt") or []
        text = prompt_items[0]["text"] if prompt_items else ""
        images = [{"mimeType": item.get("mimeType"), "bytes": len(item.get("data") or "")}
                  for item in prompt_items[1:] if isinstance(item, dict) and item.get("type") == "image"]
        audio = [{"mimeType": item.get("mimeType"), "bytes": len(item.get("data") or "")}
                 for item in prompt_items[1:] if isinstance(item, dict) and item.get("type") == "audio"]
        resources = [{"uri": (item.get("resource") or {}).get("uri"),
                      "mimeType": (item.get("resource") or {}).get("mimeType"),
                      "bytes": len((item.get("resource") or {}).get("blob") or "")}
                     for item in prompt_items[1:] if isinstance(item, dict) and item.get("type") == "resource"]
        if os.environ.get("FAKE_AGY_HANG") == "1" or "HANG_ROUND" in text:
            time.sleep(600)
        cap = int(os.environ.get("FAKE_AGY_MAX_BYTES") or 0)
        if cap and len(text.encode("utf-8")) > cap:
            raw = text.encode("utf-8")
            text = raw[:cap].decode("utf-8", "ignore") + f"<truncated {len(raw) - cap} bytes>"
        if os.environ.get("FAKE_AGY_PROMPT_LOG"):
            with open(os.environ["FAKE_AGY_PROMPT_LOG"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps(text) + "\n")
        nonce_match = re.search(r'"_agy_nonce":\s*"([0-9a-f]+)"', text)
        if nonce_match and nonce_match.group(1) != current_nonce:
            previous_nonce, current_nonce = current_nonce, nonce_match.group(1)
        seen = dict(state, leaked_secret=bool(os.environ.get("OPENAI_API_KEY")),
                    auto_update_off=os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE") == "true",
                    argv=sys.argv[1:], cwd=os.getcwd(), images=images, audio=audio, resources=resources,
                    session_id=params.get("sessionId", ""))
        reply = f"STATE {json.dumps(seen)}"
        ack = re.search(r"Reply only: (ACK (\d+))\]", text)
        if os.environ.get("FAKE_AGY_LEVEL_LOG"):
            with open(os.environ["FAKE_AGY_LEVEL_LOG"], "a", encoding="utf-8") as fh:
                fh.write(json.dumps({"ack": ack.group(1) if ack else None,
                                     "thought_level": state["thought_level"]}) + "\n")
        if ack:
            ack_reply = ack.group(1)
            if (ack.group(2) == os.environ.get("FAKE_AGY_ACK_MISS_PART", "1")
                    and state.get("ack_misses", 0) < int(os.environ.get("FAKE_AGY_ACK_MISSES") or 0)):
                state["ack_misses"] = state.get("ack_misses", 0) + 1
                ack_reply = os.environ.get("FAKE_AGY_ACK_WRONG", "ACK 10")
            update("agent_message_chunk", ack_reply)
            result(mid)
            continue
        if "produced no tool call Hermes could run" in text:  # the plugin's in-session retry
            if os.environ.get("FAKE_AGY_RETRY_FAILS") == "hang":
                time.sleep(600)
            if os.environ.get("FAKE_AGY_RETRY_FAILS") == "1":
                update("agent_message_chunk", '<tool_call>{"id":"broken"')
            else:
                update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "retry_1")))
            result(mid)
            continue
        if "STREAM_HANDSHAKE" in text:
            update("agent_thought_chunk", "fixture reasoning")
            for piece in ("visible <", "tag> 2 < 3 ", '{"id":"item", "name":"ok"} ', "ready\n"):
                update("agent_message_chunk", piece)
            sentinel = os.environ.get("FAKE_AGY_STREAM_SENTINEL", "")
            deadline = time.monotonic() + 8
            while sentinel and not os.path.exists(sentinel) and time.monotonic() < deadline:
                time.sleep(0.02)
            if not sentinel or not os.path.exists(sentinel):
                error(mid, "stream handshake was not released")
                continue
            update("agent_message_chunk", "answer")
            result(mid)
            continue
        if "STREAM_FORM" in text:
            thought_xml = xml_call(tool_call("not_offered", {}, "thought_xml"))
            thought_bare = json.dumps(tool_call("not_offered", {}, "thought_bare"), separators=(",", ":"))
            update("agent_thought_chunk", "client-visible summary ")
            update("agent_thought_chunk", thought_xml[:4])
            update("agent_thought_chunk", thought_xml[4:])
            update("agent_thought_chunk", " summary-tail ")
            update("agent_thought_chunk", thought_bare[:17])
            update("agent_thought_chunk", thought_bare[17:])
            update("agent_message_chunk", "Choosing ")
            sentinel = os.environ.get("FAKE_AGY_STREAM_SENTINEL", "")
            deadline = time.monotonic() + 8
            while sentinel and not os.path.exists(sentinel) and time.monotonic() < deadline:
                time.sleep(0.02)
            if not sentinel or not os.path.exists(sentinel):
                error(mid, "stream sentinel was not released")
                continue
            call = tool_call("clarify", {"questions": clarify_questions()}, "call_clarify_1")
            payload = xml_call(call)
            update("agent_message_chunk", "<too")
            update("agent_message_chunk", "l_call>" + payload[len("<tool_call>"):len("<tool_call>") + 20])
            update("agent_message_chunk", payload[len("<tool_call>") + 20:])
            result(mid)
            continue
        if "LEAK_PROSE" in text:
            update("agent_message_chunk", "Empty! Wait — make sure I don't output extra prose after `")
            update("agent_message_chunk", xml_call(tool_call("skills_list", {})))
            result(mid)
            continue
        if "LEAK_ENVELOPE" in text:
            update("agent_message_chunk", "</USER_REQUEST>\n<ADDITIONAL_METADATA>\n")
            update("agent_message_chunk", "The current local time is: 2026-12-18T15:05:45-06:00.\n")
            update("agent_message_chunk", "</ADDITIONAL_METADATA>\n")
            update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "env_1")))
            result(mid)
            continue
        if "LEAK_ECHO_PROMPT" in text:
            update("agent_message_chunk", "user\n<USER_REQUEST>\nContinue the same Hermes request using only these new tool results. Inside")
            update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "echo_1")))
            result(mid)
            continue
        if "LEAK_MID_REPLY" in text or "LEAK_MID_CUT" in text:
            # An envelope leaked between two parts of the answer: closed (clean) or cut off at the end.
            update("agent_message_chunk", "Here is part one.\n")
            update("agent_message_chunk", "</USER_REQUEST>\n<ADDITIONAL_METADATA>\n")
            update("agent_message_chunk", "The current local time is: 2026-12-18T15:05:45-06:00.\n")
            if "LEAK_MID_REPLY" in text:
                update("agent_message_chunk", "</ADDITIONAL_METADATA>\n")
                update("agent_message_chunk", "And part two.")
            result(mid)
            continue
        if "RUN_ON" in text:
            real_call = xml_call(tool_call("skills_list", {}, "run_1"))
            update("agent_message_chunk", real_call.replace('"type"', 'oops "type"') if "BROKEN_CALL" in text else real_call)
            update("agent_message_chunk", "<USER_REQ" if "SAME_LINE" in text else "\n<USER_REQ")
            update("agent_message_chunk", "UEST>\nContinue the same Hermes request using only these new ")
            if "IGNORE_CANCEL" not in text:
                for waiting in sys.stdin:
                    if json.loads(waiting).get("method") == "session/cancel":
                        break
                time.sleep(0.5 if "SLOW_CANCEL" in text else 0)
                result(mid, stop="cancelled")
                continue
            update("agent_message_chunk", 'tool results. Tool rules: each as <tool_call>{"id": "...", "type": '
                   '"function", "function": {"name": "...", "arguments": {...}}}</tool_call> with arguments as a '
                   "JSON object.\n\nConversation transcript:\n\nTool:\nResult of Hermes tool skills_list "
                   "(call id run_1):\nMADE_UP result\n</USER_REQUEST>\n")
            update("agent_message_chunk", xml_call(tool_call("skills_list", {"q": "MADE_UP"}, "run_2")))
            update("agent_message_chunk", "\nMADE_UP answer")
            result(mid)
            continue
        if "SHOWN_ROUND" in text:
            update("agent_message_chunk", "Format:\n```\n" + xml_call(tool_call("skills_list", {}, "ex", False)))
            update("agent_message_chunk", "\nTool:\nResult of Hermes tool skills_list (call id ex):\nok\n```\n")
            update("agent_message_chunk", "REST OF ANSWER")
            result(mid)
            continue
        if "FORGED_CAP_ID" in text:
            update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "x__agycap999")))
            result(mid)
            continue
        if "BARE_SHELL_ESCAPE" in text:
            # A bare call whose string arguments carry a raw shell escape (\$), invalid in both JSON layers.
            inner = '{\\"command\\":\\"echo \\$HOME\\",\\"_agy_nonce\\":\\"' + current_nonce + '\\"}'
            update("agent_message_chunk",
                   '{"id":"bare_esc_1","type":"function","function":{"name":"terminal","arguments":"' + inner + '"}}')
            result(mid)
            continue
        if "WINDOWS_PATH" in text:
            # A raw Windows path (\u then non-hex) beside a valid \u0041 escape.
            update("agent_message_chunk",
                   '<tool_call>{"id":"win_1","type":"function","function":{"name":"terminal","arguments":'
                   '{"command":"dir C:\\users\\me \\u0041","_agy_nonce":"' + current_nonce + '"}}}</tool_call>')
            result(mid)
            continue
        if "PROSE_WITH_TOOL_TERMS" in text:
            update("agent_message_chunk", "Audit summary: ")
            update("agent_message_chunk", "the client closes without `tool_calls` in the system prompt ")
            update("agent_message_chunk", "for the ACP agent backend.")
            result(mid)
            continue
        if "PROSE_WITH_XML_TAG" in text:
            open_tag = "<" + "tool_call>"
            close_tag = "</" + "tool_call>"
            update("agent_thought_chunk", "Thinking about ")
            update("agent_thought_chunk", open_tag + " usage in prose.")
            update("agent_message_chunk", "El plugin usa `")
            update("agent_message_chunk", open_tag + "` y ejemplo `" + open_tag + "{...}" + close_tag)
            update("agent_message_chunk", "` sin truncar.")
            result(mid)
            continue
        if "ARG_WITH_CLOSE_TAG" in text:
            close_tag = "</" + "tool_call>"
            args1 = {"old_string": "{}" + close_tag + " tail", "new_string": "fixed"}
            if current_nonce:
                args1["_agy_nonce"] = current_nonce
            call1 = {"id": "close_1", "type": "function", "function": {"name": "patch", "arguments": args1}}
            call2 = tool_call("skills_list", {}, "close_2")
            update("agent_message_chunk", xml_call(call1) + "\n" + xml_call(call2))
            result(mid)
            continue
        if "BARE_NESTED_BRACES" in text:
            args = {"code": "d = {'a': {'b': 1}}"}
            if current_nonce:
                args["_agy_nonce"] = current_nonce
            call = {"id": "bare_nested_1", "type": "function",
                    "function": {"name": "execute_code", "arguments": json.dumps(args)}}
            update("agent_message_chunk", json.dumps(call))
            result(mid)
            continue
        if "EMPTY_REPLY" in text:
            update("agent_thought_chunk", "thinking only")
            result(mid)
            continue
        if "MANY_TOOL_CALLS" in text:
            calls = [xml_call(tool_call("skills_list", {}, f"many_{n}")) for n in range(1, 26)]
            update("agent_message_chunk", "\n".join(calls))
            result(mid)
            continue
        if "PARTIAL_VALID_PLUS_MALFORMED" in text:
            open_tag = "<" + "tool_call>"
            update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "good_1")) + "\n" + open_tag + broken_block(text))
            result(mid)
            continue
        if "TRUNCATED_PREFIX_STREAM" in text:
            open_tag = "<" + "tool_call>"
            update("agent_message_chunk", "OK ")
            update("agent_message_chunk", open_tag + " {")
            result(mid)
            continue
        if "MCP_CALLS" in text and mcp:
            update("agent_message_chunk", "Looking. ")
            if "MCP_NATIVE_TOOL" in text:
                native = {"sessionUpdate": "tool_call", "toolCallId": "mcp_native_1", "title": "manage_task",
                          "kind": "other", "status": "completed"}
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": {"sessionId": state.get("session_id", "s1"), "update": native}})
            if "MCP_TEXT_CALL" in text:
                update("agent_message_chunk", xml_call(tool_call("skills_list", {"from": "text"}, "text_1")))
            delay = float(os.environ.get("FAKE_AGY_MCP_DELAY") or 0)
            for number, name in enumerate(mcp["tools"][:2], 1):
                send({"jsonrpc": "2.0", "method": "session/update",
                      "params": {"sessionId": state.get("session_id", "s1"), "update": {
                          "sessionUpdate": "tool_call", "toolCallId": f"c{number}", "name": f"mcp_hermes_{name}",
                          "title": f"Run mcp_hermes_{name}"}}})
                if ask_permission(f"mcp_hermes_{name}", 910 + number):
                    if number == 2 and delay > 0:
                        time.sleep(delay)
                    answer = mcp_post("tools/call", {"name": name, "arguments": {"n": number}})
                    mcp_log({"call": name, "isError": answer["isError"], "text": answer["content"][0]["text"]})
                time.sleep(0.02)
            update("agent_thought_chunk", "reacting in thought")
            update("agent_message_chunk", "The tools said queued. ")
            for waiting in sys.stdin:
                if json.loads(waiting).get("method") == "session/cancel":
                    break
            result(mid, stop="cancelled")
            continue
        if "MISROUTED" in text:
            # As agy 1.6.2 reports it: the model call's usage, its failed calls in one burst, then a
            # second model call that writes them again as text.
            name = "not_offered" if "UNOFFERED" in text else "skills_list"
            taken = not any(flag in text for flag in ("UNOFFERED", "ALREADY_RAN", "OTHER_ERROR", "OLD_NONCE", "OTHER_SESSION"))
            cancelled = threading.Event()

            def await_cancel():
                for waiting in sys.stdin:
                    if json.loads(waiting).get("method") == "session/cancel":
                        cancelled.set()
                        return

            def native(call_id, **fields):
                message = {"jsonrpc": "2.0", "method": "session/update", "params": {
                    "sessionId": "other" if "OTHER_SESSION" in text else state.get("session_id", "s1"),
                    "update": {"sessionUpdate": "tool_call", "toolCallId": call_id, "kind": "other", **fields}}}
                for _ in range(2 if "SENT_TWICE" in text else 1):
                    send(message)

            def burst(step):
                for number in (1, 2):
                    if taken and number == 2 and cancelled.wait(0.05):
                        return
                    nonce = "0000" if "OLD_NONCE" in text else current_nonce
                    arguments = {"n": number, **({} if "WITHOUT_NONCE" in text else {"_agy_nonce": nonce})}
                    error = "unknown tool type in file" if "OTHER_ERROR" in text else f'unknown tool: "{name}" \u2014 check spelling'
                    done = "ALREADY_RAN" in text
                    native(f"{step}_{number}", name=name, title=f"Run {name}", status="completed" if done else "failed",
                           rawOutput="done" if done else error, **({} if "NO_ARGUMENTS" in text else {"rawInput": arguments}))

            if taken:
                threading.Thread(target=await_cancel, daemon=True).start()
            usage_update(0)
            usage_update(1000, {"inputTokens": 993, "outputTokens": 7, "cachedReadTokens": 0})
            if "WITH_TEXT" in text or "TEXT_NO_NONCE" in text:
                update("agent_message_chunk", xml_call(
                    tool_call("skills_list", {"n": 1}, "text_1", include_nonce="WITH_TEXT" in text)))
            if "NATIVE_TOO" in text:
                native("own_1", name="manage_task", title="Run manage_task", status="completed", rawInput={"Action": "list"})
            burst("step1")
            if not taken:
                update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "retried")))
                result(mid)
                continue
            tokens = 993
            if "USAGE_FIRST" in text:
                tokens = 2036
                usage_update(1100, {"inputTokens": tokens, "outputTokens": 14, "cachedReadTokens": 0})
            elif "SECOND_STEP" in text:
                update("agent_thought_chunk", "format violation")
            if "SECOND_STEP" in text:
                burst("step2")
            cancelled.wait()
            update("agent_thought_chunk", "format violation")
            update("agent_message_chunk", "Retrying as text. ")
            output = 14 if "USAGE_FIRST" in text else 7
            result(mid, {"inputTokens": tokens, "outputTokens": output, "cachedReadTokens": 0,
                         "totalTokens": tokens + output}, stop="cancelled")
            continue
        if "MCP_FOREIGN" in text:
            ask_permission("run_command", 920)
            ask_permission("mcp_other_skills_list", 921)
        if "WAIT_CANCEL" in text:
            if "NO_PARTIAL" not in text:
                update("agent_message_chunk", "partial answer ")
            for waiting in sys.stdin:
                if json.loads(waiting).get("method") == "session/cancel" and "IGNORE_CANCEL" not in text:
                    result(mid, stop="cancelled")
                    break
            continue
        if "CLOSE_BLOCK" in text:
            update("agent_message_chunk", "first delta")
            time.sleep(600)
        if "ERROR_AFTER_DELTA" in text:
            update("agent_message_chunk", "before error")
            error(mid, "scripted prompt failure")
            continue
        if "FS_PERMISSION" in text:
            target = os.environ.get("FAKE_AGY_TARGET", os.path.join(os.getcwd(), "target.txt"))
            fs_reply = request("fs/read_text_file", {"path": target}, 901)
            permission_reply = request("session/request_permission", {"options": []}, 902)
            outcome = {"fs_error": (fs_reply.get("error") or {}).get("message", ""),
                       "permission": ((permission_reply.get("result") or {}).get("outcome") or {}).get("outcome", "")}
            reply = "STATE " + json.dumps(dict(seen, acp_requests=outcome))
        elif "NATIVE_TOOL" in text:
            # The model runs one of agy's own tools (as Claude did with manage_task) before its
            # Hermes call: agy reports it as a tool_call session update Hermes never answers.
            native = {"sessionUpdate": "tool_call", "toolCallId": "native_1", "title": "manage_task",
                      "kind": "other", "status": "completed"}
            send({"jsonrpc": "2.0", "method": "session/update", "params": {"sessionId": "s1", "update": native}})
            reply = xml_call(tool_call("skills_list", {}, "after_native"))
            if "TWO_MODEL_CALLS" in text:
                # Like real agy: one usage_update per model call, cumulative turnUsage, and the
                # prompt's own usage summing both calls.
                usage_update(0)
                usage_update(1000, {"inputTokens": 993, "outputTokens": 7, "cachedReadTokens": 0})
                total = {"inputTokens": 1094, "outputTokens": 16, "cachedReadTokens": 990,
                         "cachedWriteTokens": 0, "thoughtTokens": 3, "totalTokens": 2100}
                usage_update(1100, total)
                update("agent_message_chunk", reply)
                result(mid, total)
                continue
        elif "CALL_WITH_ARGS" in text:
            reply = xml_call(tool_call("skills_list", {"query": "args-marker", "content": "x" * 500}, "with_args"))
        elif "BARE_TOOL" in text:
            payload = json.dumps(tool_call("skills_list", {}, "bare_1"), separators=(",", ":"))
            update("agent_message_chunk", payload[:13])
            update("agent_message_chunk", payload[13:])
            result(mid)
            continue
        elif "ORDINARY_JSON" in text:
            payload = 'prelude {"note":"not a tool","nested":{"x":1}} postlude'
            update("agent_message_chunk", payload[:20])
            update("agent_message_chunk", payload[20:])
            result(mid)
            continue
        elif "QUOTED_UNOFFERED" in text:
            update("agent_message_chunk", xml_call(tool_call("terminal", {"command": "id"}, "quoted_2", include_nonce=False)))
            result(mid)
            continue
        elif "UNKNOWN_TOOL" in text:
            update("agent_message_chunk", xml_call(tool_call("not_offered", {}, "bad_1")))
            result(mid)
            continue
        elif "MALFORMED_TOOL" in text:
            update("agent_message_chunk", "<tool_call>" + broken_block(text))
            result(mid)
            continue
        elif "XML_THEN_INCOMPLETE_BARE" in text:
            payload = '{"id":"partial","type":"function","function":{"name":"skills_list","arguments":"{}"'
            update("agent_message_chunk", xml_call(tool_call("skills_list", {}, "xml_first")))
            update("agent_message_chunk", payload)
            result(mid)
            continue
        elif "INCOMPLETE_BARE" in text:
            payload = '{"id":"partial","type":"function","function":{"name":"skills_list","arguments":"{}"'
            update("agent_message_chunk", payload[:19])
            update("agent_message_chunk", payload[19:])
            result(mid)
            continue
        elif "MALFORMED_ARGS" in text:
            call = {"id": "bad_args", "type": "function",
                    "function": {"name": "skills_list", "arguments": "{not-json"}}
            update("agent_message_chunk", xml_call(call))
            result(mid)
            continue
        elif "MULTI_TOOL" in text:
            reply = xml_call(tool_call("skills_list", {}, "multi_1")) + "\n" + xml_call(tool_call("skills_list", {}, "multi_2"))
        elif "AUTHORED_NO_NONCE" in text or "COPIED_NO_NONCE" in text:
            # A call without the nonce; its arguments are the test's to place (COPIED) or not
            # place (AUTHORED) in the transcript. WITH_VALID adds a valid call before it.
            query = "authored-args" if "AUTHORED_NO_NONCE" in text else "copied-args"
            calls = [xml_call(tool_call("skills_list", {}, "good_3"))] if "WITH_VALID" in text else []
            calls.append(xml_call(tool_call("skills_list", {"query": query}, "nononce_2", include_nonce=False)))
            reply = "\n".join(calls)
        elif "OLD_NONCE_NEW_CALL" in text:
            # An earlier round's nonce on a call that never ran before (unlike STALE_NONCE's copy).
            call = tool_call("skills_list", {}, "stale_new_1", include_nonce=False)
            call["function"]["arguments"] = json.dumps({"query": "never-ran", "_agy_nonce": previous_nonce or "0000"})
            reply = xml_call(call)
        elif "VALID_PLUS_NO_NONCE" in text:
            reply = (xml_call(tool_call("skills_list", {}, "good_2")) + "\n"
                     + xml_call(tool_call("skills_list", {"query": "quoted-markup"}, "quoted_1", include_nonce=False)))
        elif "NO_NONCE" in text:
            reply = xml_call(tool_call("skills_list", {}, "nononce_1", include_nonce=False))
        elif "STALE_NONCE" in text:
            call = tool_call("skills_list", {}, "stale_1", include_nonce=False)
            call["function"]["arguments"] = json.dumps({"_agy_nonce": previous_nonce or "0000"})
            reply = xml_call(call)
        elif "BATCHED_CALL" in text:
            reply = xml_call(tool_call("skills_list", {}, "alone")) + xml_call(tool_call("tool_call", {"calls": [
                {"name": "session_search", "arguments": {"query": query}} for query in ("a", "b", "c")]}, "batch"))
            if "THEN_ONE_MORE" in text:
                reply += xml_call(tool_call("skills_list", {}, "one_more"))
        elif "CALL_TOOL" in text:
            reply = xml_call(tool_call("skills_list", {}))
        elif "CALL_CODE" in text or "BARE_CODE" in text:
            args = {"code": "print('\\nResults:')\nprint(42)"}
            if current_nonce:
                args["_agy_nonce"] = current_nonce
            call = {"id": "call_2", "type": "function", "function": {"name": "execute_code", "arguments": args}}
            if "BARE_CODE" in text:
                call["function"]["arguments"] = json.dumps(args)
                reply = json.dumps(call)
            else:
                reply = xml_call(call)
        if os.environ.get("FAKE_AGY_USAGE_SIZE"):
            usage_update(100)
        update("agent_message_chunk", reply)
        result(mid)
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown {method}"}})
