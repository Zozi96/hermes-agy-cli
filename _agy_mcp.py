"""Loopback MCP server that offers Hermes' tools to agy as native tools (opt-in).

agy lists the tools as ``mcp_hermes_<name>`` and the model calls them through its own function-calling
channel instead of writing ``<tool_call>`` text. Nothing runs here: Hermes executes a round's tools only
after the reply, while agy waits for each call before it starts the next one of a batch and gives up
after 3 minutes (verified live against agy 1.6.1). So every call is answered at once with a "queued"
note, and when no further call arrives the client ends the turn with ``session/cancel``, gives Hermes
the whole batch and sends the results in the next prompt, as the text bridge does.

The server listens on 127.0.0.1 only and answers only requests that carry its random bearer token.
Standard library only, no imports from the client module.
"""

from __future__ import annotations

import contextlib
import hashlib
import hmac
import json
import logging
import re
import secrets
import socket
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from typing import Any, Callable

logger = logging.getLogger(__name__.replace("_agy_mcp", "agy_acp_client"))

SERVER_NAME = "hermes"
TOOL_PREFIX = f"mcp_{SERVER_NAME}_"
# agy drops, without a word, tools whose prefixed name is over 64 characters or holds anything else
# than these, and the ones past some total size: 38 KB of real Hermes schemas and 86 tools with about
# 60 KB arrived whole, 150 tools did not.
_WIRE_NAME = re.compile(r"[A-Za-z0-9_-]{1,%d}" % (64 - len(TOOL_PREFIX)))
MAX_SCHEMA_CHARS = 50_000
MAX_TOOLS = 80
_MAX_BODY_BYTES = 16 * 1024 * 1024
# Any local program can open a connection before it proves anything: few at a time, and not for long.
_MAX_CONNECTIONS = 16
_CONNECTION_SECONDS = 10
# How long after a call the batch counts as complete. agy starts a batch only once the model's reply
# is whole and then sends its calls about 5 ms apart.
QUIET_SECONDS = 0.25
IN_FLIGHT_SECONDS = 5.0
_QUEUED = ("Queued in Hermes. This is not the result: Hermes runs the call after this reply and sends the real "
           "result in the next message. Do not call it again and do not act on this note.")
_CLOSED = "Not run: Hermes takes tool calls only while it waits for the answer to a request."


def wire_tools(tools: Any) -> tuple[list[dict[str, Any]], dict[str, str]]:
    """OpenAI tool schemas as MCP tools, plus the map from each MCP name back to the Hermes name."""
    offered: list[dict[str, Any]] = []
    names: dict[str, str] = {}
    for tool in tools or []:
        function = tool.get("function") if isinstance(tool, dict) else None
        name = str(function.get("name") or "").strip() if isinstance(function, dict) else ""
        if not isinstance(function, dict) or not name:
            continue
        wire = name
        if not _WIRE_NAME.fullmatch(name) or name in names:
            digest = hashlib.sha256(name.encode("utf-8")).hexdigest()[:8]
            wire = f"{re.sub(r'[^A-Za-z0-9_-]', '_', name)[:40]}_{digest}"
        schema = function.get("parameters")
        names[wire] = name
        offered.append({"name": wire, "description": str(function.get("description") or ""),
                        "inputSchema": schema if isinstance(schema, dict) and schema else
                        {"type": "object", "properties": {}}})
    return offered, names


def fits(tools: Any) -> bool:
    """Whether agy takes every one of *tools*; past its limits it drops some silently."""
    offered, _ = wire_tools(tools)
    return 0 < len(offered) <= MAX_TOOLS and len(json.dumps(offered, ensure_ascii=False)) <= MAX_SCHEMA_CHARS


class ToolServer:
    """One session's tools. ``begin``/``end`` bracket the only time calls are taken."""

    def __init__(self, tools: Any) -> None:
        self._tools, self._names = wire_tools(tools)
        self._token = secrets.token_urlsafe(32)
        self._lock = threading.Lock()
        self._calls: list[tuple[str, dict[str, Any]]] = []
        self._expected: list[str] = []
        self._on_quiet: Callable[[], None] | None = None  # set while calls are taken
        self._timer: threading.Timer | None = None
        self.listed = threading.Event()  # agy has read the tool list
        self._httpd = _Server(("127.0.0.1", 0), type("_Bound", (_Handler,), {"owner": self}))
        self._host = f"127.0.0.1:{self._httpd.server_port}"
        self._thread = threading.Thread(target=self._httpd.serve_forever, kwargs={"poll_interval": 0.1}, daemon=True)
        self._thread.start()

    def __enter__(self) -> ToolServer:
        return self

    def __exit__(self, *_: Any) -> None:
        self.end()
        self._httpd.shutdown()
        self._httpd.server_close()

    def spec(self) -> dict[str, Any]:
        """This server as an ACP ``mcpServers`` entry."""
        return {"type": "http", "name": SERVER_NAME, "url": f"http://{self._host}/mcp",
                "headers": [{"name": "Authorization", "value": f"Bearer {self._token}"}],
                "_meta": {"antigravity": {"forceAllToolsEager": True}}}

    def aliases(self) -> dict[str, str]:
        """Map shortened MCP wire names back to their original Hermes tool names."""
        return {wire: orig for wire, orig in self._names.items() if wire != orig}

    def offers(self, agy_name: Any) -> bool:
        """Whether *agy_name* is one of these tools as agy names it."""
        return (isinstance(agy_name, str) and agy_name.startswith(TOOL_PREFIX)
                and agy_name[len(TOOL_PREFIX):] in self._names)

    @property
    def called(self) -> bool:
        """Whether the reply in flight already queued a call: what it writes from there on is only
        its reaction to the queued notes."""
        return bool(self._calls)

    def begin(self, on_quiet: Callable[[], None]) -> None:
        """Take calls from now on; *on_quiet* runs once a batch looks complete."""
        with self._lock:
            self._calls, self._expected, self._on_quiet = [], [], on_quiet

    def end(self) -> list[tuple[str, dict[str, Any]]]:
        """Stop taking calls and return the queued ones as ``(Hermes tool name, arguments)``, in order."""
        with self._lock:
            calls, self._calls, self._expected, self._on_quiet = self._calls, [], [], None
            if self._timer is not None:
                self._timer.cancel()
                self._timer = None
        return calls

    def expect(self, agy_name: str) -> None:
        """agy may now call *agy_name* once: its permission request was granted. That starts the quiet
        time over, and keeps out a late call of an earlier round, which no request of this one announced."""
        with self._lock:
            self._expected.append(agy_name.removeprefix(TOOL_PREFIX))
            self._restart_timer()

    def _restart_timer(self) -> None:
        if self._timer is not None:
            self._timer.cancel()
            self._timer = None
        if self._on_quiet is None or not self._calls:
            return

        def fire() -> None:
            with self._lock:
                if self._timer is not timer or self._on_quiet is None:
                    return
                self._timer, on_quiet = None, self._on_quiet
            on_quiet()

        delay = max(QUIET_SECONDS, IN_FLIGHT_SECONDS) if self._expected else QUIET_SECONDS
        timer = self._timer = threading.Timer(delay, fire)
        timer.daemon = True
        timer.start()

    def authorized(self, headers: Any) -> bool:
        """The bearer token, the exact host (no DNS rebinding) and no browser origin."""
        sent = str(headers.get("Authorization") or "").encode("utf-8", "replace")
        return (hmac.compare_digest(sent, f"Bearer {self._token}".encode("ascii"))
                and headers.get("Host") == self._host and headers.get("Origin") is None)

    def answer(self, method: Any, params: dict[str, Any]) -> dict[str, Any] | None:
        """The JSON-RPC result for *method*, or ``None`` when it is not supported."""
        if method == "initialize":
            version = params.get("protocolVersion")
            return {"protocolVersion": version if isinstance(version, str) else "2025-06-18",
                    "capabilities": {"tools": {}}, "serverInfo": {"name": SERVER_NAME, "version": "1"}}
        if method == "ping":
            return {}
        if method == "tools/list":
            self.listed.set()
            return {"tools": self._tools}
        if method == "tools/call":
            error, text = self._queue(params.get("name"), params.get("arguments"))
            return {"content": [{"type": "text", "text": text}], "isError": error}
        return None

    def _queue(self, wire_name: Any, arguments: Any) -> tuple[bool, str]:
        name = self._names.get(wire_name) if isinstance(wire_name, str) else None
        if name is None:
            return True, "Not run: Hermes offers no such tool."
        if arguments is None:
            arguments = {}
        if not isinstance(arguments, dict):
            return True, "Not run: the arguments must be a JSON object."
        with self._lock:
            if self._on_quiet is None or wire_name not in self._expected:
                return True, _CLOSED
            self._expected.remove(wire_name)
            self._calls.append((name, arguments))
            self._restart_timer()
        return False, _QUEUED


class _Server(ThreadingHTTPServer):
    def __init__(self, *args: Any) -> None:
        self._slots = threading.BoundedSemaphore(_MAX_CONNECTIONS)
        super().__init__(*args)

    def process_request(self, request: Any, client_address: Any) -> None:
        if not self._slots.acquire(blocking=False):
            return self.shutdown_request(request)
        try:
            super().process_request(request, client_address)
        except BaseException:
            self._slots.release()
            raise

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        def cut() -> None:
            with contextlib.suppress(OSError):
                request.shutdown(socket.SHUT_RDWR)

        limit = threading.Timer(_CONNECTION_SECONDS, cut)  # for the whole connection, not for each read
        limit.daemon = True
        try:
            limit.start()
            super().process_request_thread(request, client_address)
        finally:
            limit.cancel()
            self._slots.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        logger.debug("a connection to Hermes' tool server failed", exc_info=True)  # not on Hermes' stderr


class _Handler(BaseHTTPRequestHandler):
    owner: ToolServer
    protocol_version = "HTTP/1.1"
    server_version = "hermes"
    sys_version = ""

    def log_message(self, format: str, *args: Any) -> None:  # noqa: A002 - the base class names it
        pass

    def _send(self, status: int, payload: Any = None) -> None:
        body = b"" if payload is None else json.dumps(payload).encode("utf-8")
        self.send_response(status)
        self.send_header("Connection", "close")  # one request each, so none stays open between rounds
        self.send_header("Content-Type", "application/json")
        self.send_header("Content-Length", str(len(body)))
        self.end_headers()
        self.wfile.write(body)

    def _refuse(self) -> None:
        self._send(405 if self.owner.authorized(self.headers) else 401)

    do_GET = do_DELETE = do_PUT = _refuse

    def do_POST(self) -> None:
        if not self.owner.authorized(self.headers):
            return self._send(401)
        if self.path != "/mcp":
            return self._send(404)
        length = str(self.headers.get("Content-Length") or "")
        if not (length.isascii() and length.isdigit()) or int(length) > _MAX_BODY_BYTES:
            return self._send(413)
        try:
            message = json.loads(self.rfile.read(int(length)))
        except (ValueError, RecursionError):
            message = None
        if not isinstance(message, dict):
            return self._send(400)
        if message.get("id") is None:  # a notification
            return self._send(202)
        params = message.get("params")
        result = self.owner.answer(message.get("method"), params if isinstance(params, dict) else {})
        outcome = {"result": result} if result is not None else {
            "error": {"code": -32601, "message": "Method not found"}}
        self._send(200, {"jsonrpc": "2.0", "id": message["id"], **outcome})
