"""Scripted stand-in for ``agy acp`` used by the tests (stdlib only, any OS).

Speaks the slice of ACP the plugin uses and reports what it saw, so tests can assert on it:
the reply text is ``STATE <json>`` with the selected model, thought_level and whether
``OPENAI_API_KEY`` leaked into the child. A prompt containing ``CALL_TOOL`` answers with a
Hermes ``<tool_call>`` block. With ``FAKE_AGY_CHILD_PIDFILE`` set it starts a long-lived helper
process (like agy's own helpers) and writes its pid there; ``FAKE_AGY_HANG=1`` makes
``session/prompt`` never answer.
"""

import json
import os
import subprocess
import sys
import time

state = {"model": "gemini-4-neon", "thought_level": "high"}


def send(message):
    sys.stdout.write(json.dumps(message) + "\n")
    sys.stdout.flush()


def options():
    return [
        {"id": "model", "category": "model", "type": "select", "currentValue": state["model"],
         "options": [{"value": v, "name": v} for v in ("gemini-4-neon", "gemini-4-carbon", "claude-opus-5-5")]},
        {"id": "thought_level", "category": "thought_level", "type": "select", "currentValue": state["thought_level"],
         "options": [{"value": v, "name": v} for v in ("low", "medium", "high", "xhigh")]},
    ]


pidfile = os.environ.get("FAKE_AGY_CHILD_PIDFILE")
if pidfile:
    helper = subprocess.Popen([sys.executable, "-c", "import time; time.sleep(600)"])
    with open(pidfile, "w", encoding="utf-8") as fh:
        fh.write(str(helper.pid))

for line in sys.stdin:
    msg = json.loads(line)
    method, mid, params = msg.get("method"), msg.get("id"), msg.get("params") or {}
    if method == "initialize":
        send({"jsonrpc": "2.0", "id": mid, "result": {"protocolVersion": 1, "agentCapabilities": {}}})
    elif method == "session/new":
        send({"jsonrpc": "2.0", "id": mid, "result": {"sessionId": "s1", "configOptions": options()}})
    elif method == "session/set_config_option":
        state[params["configId"]] = params["value"]
        send({"jsonrpc": "2.0", "id": mid, "result": {"configOptions": options()}})
    elif method == "session/prompt":
        if os.environ.get("FAKE_AGY_HANG") == "1":
            time.sleep(600)
        text = params["prompt"][0]["text"]
        seen = dict(state, leaked_secret=bool(os.environ.get("OPENAI_API_KEY")),
                    auto_update_off=os.environ.get("AGY_CLI_DISABLE_AUTO_UPDATE") == "true")
        reply = f"STATE {json.dumps(seen)}"
        if "CALL_TOOL" in text:
            call = {"id": "call_1", "type": "function", "function": {"name": "skills_list", "arguments": "{}"}}
            reply = f"<tool_call>{json.dumps(call)}</tool_call>"
        send({"jsonrpc": "2.0", "method": "session/update",
              "params": {"sessionId": "s1", "update": {"sessionUpdate": "agent_message_chunk",
                                                     "content": {"type": "text", "text": reply}}}})
        send({"jsonrpc": "2.0", "id": mid, "result": {"stopReason": "end_turn", "usage": {
            "inputTokens": 100, "outputTokens": 7, "cachedReadTokens": 40, "cachedWriteTokens": 0,
            "thoughtTokens": 3, "totalTokens": 107}}})
    elif mid is not None:
        send({"jsonrpc": "2.0", "id": mid, "error": {"code": -32601, "message": f"unknown {method}"}})
