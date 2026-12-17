"""Behavioral tests for the agy-cli client against a scripted ACP agent (tests/fake_agy.py).

Needs Hermes' source on the import path (for ``agent.acp_client``). Point HERMES_AGENT_SRC at a
hermes-agent checkout or install dir when it is not importable already:

    HERMES_AGENT_SRC=/path/to/hermes-agent python -m unittest discover -s tests -v
"""

from __future__ import annotations

import hashlib
import importlib.util
import json
import os
import re
import shlex
import sys
import tempfile
import threading
import time
import unittest
from datetime import datetime, timedelta, timezone
from pathlib import Path
from types import SimpleNamespace
from unittest import mock

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "tests" / "fake_agy.py")
if src := os.environ.get("HERMES_AGENT_SRC"):
    sys.path.insert(0, src)
sys.path.insert(0, str(ROOT))

try:
    import agy_acp_client as m
except ImportError as exc:  # pragma: no cover - environment guard
    raise unittest.SkipTest(f"Hermes source not importable ({exc}); set HERMES_AGENT_SRC") from exc


_PROFILE_MODULE = None


def profile_module():
    """Load the plugin package itself (not the installed copy) once, with relative imports intact."""
    global _PROFILE_MODULE
    if _PROFILE_MODULE is None:
        spec = importlib.util.spec_from_file_location(
            "agy_cli_plugin_under_test", ROOT / "__init__.py", submodule_search_locations=[str(ROOT)])
        module = importlib.util.module_from_spec(spec)
        sys.modules[spec.name] = module
        spec.loader.exec_module(module)
        _PROFILE_MODULE = module
    return _PROFILE_MODULE


def _alive(pid: int) -> bool:
    if os.name == "nt":
        import ctypes

        handle = ctypes.windll.kernel32.OpenProcess(0x1000, False, pid)  # PROCESS_QUERY_LIMITED_INFORMATION
        if not handle:
            return False
        code = ctypes.c_ulong()
        ctypes.windll.kernel32.GetExitCodeProcess(handle, ctypes.byref(code))
        ctypes.windll.kernel32.CloseHandle(handle)
        return code.value == 259  # STILL_ACTIVE
    try:
        os.kill(pid, 0)
    except OSError:
        return False
    try:  # a zombie waiting for its reaper is already dead
        return "\nState:\tZ" not in Path(f"/proc/{pid}/status").read_text()
    except OSError:
        return True


def _wait_dead(pid: int, seconds: float = 10.0) -> bool:
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if not _alive(pid):
            return True
        time.sleep(0.1)
    return False


class PureHelpers(unittest.TestCase):
    def test_split_model_id(self):
        fams = ["gemini-4-neon", "claude-opus-5-5"]
        self.assertEqual(m.split_model_id("gemini-4-neon-xhigh", fams), ("gemini-4-neon", "xhigh"))
        self.assertEqual(m.split_model_id("gemini-4-neon-high", fams), ("gemini-4-neon", "high"))
        self.assertEqual(m.split_model_id("claude-opus-5-5", fams), ("claude-opus-5-5", None))
        self.assertEqual(m.split_model_id("other-low", fams), ("other-low", None))
        self.assertEqual(m.split_model_id("agy-cli", fams), (None, None))

    def test_split_prompt_round_trips_within_the_limit(self):
        text = "".join(f"línea {i}: {'ñ' * (i % 50)}\n" for i in range(400)) + "x" * 5000 + "\nfin"
        parts = m.split_prompt(text, 1000)
        self.assertGreater(len(parts), 1)
        self.assertEqual("".join(parts), text)
        self.assertTrue(all(len(p.encode("utf-8")) <= 1000 for p in parts))
        self.assertEqual(m.split_prompt("short", 1000), ["short"])

    def test_live_parts_keep_ordinary_markup_flowing_and_flush_edge_bytes(self):
        cases = [
            (["a < b"], "a < b"),
            (["a <", " b"], "a < b"),
            (["a <", "tool", "x"], "a <toolx"),
            (['{"id":"it', 'em", "name":"ok"} '], '{"id":"item", "name":"ok"} '),
            (["single <"], "single <"),
            (["single {"], "single {"),
        ]
        for chunks, expected in cases:
            events = []
            parts = m._LiveParts(events.append, "content")
            for chunk in chunks:
                parts.append(chunk)
            parts.flush_pending()
            self.assertEqual("".join(text for _, text in events), expected)
        events = []
        incomplete = m._LiveParts(events.append, "content")
        incomplete.append("before <tool_ca")
        incomplete.flush_pending()
        self.assertEqual(events, [("content", "before ")])
        self.assertEqual(incomplete.pending, "")

    def test_self_talk_about_output_rules_goes_to_reasoning_not_content(self):
        events = []
        parts = m._LiveParts(events.append, "content")
        parts.append("Empty! Wait — make sure I don't ")
        parts.append("output extra prose after `")
        parts.append("<tool_call>{}</tool_call>")
        parts.flush_pending()
        self.assertEqual([field for field, _ in events], ["reasoning_content"] * 2)
        self.assertEqual("".join(text for _, text in events),
                         "Empty! Wait — make sure I don't output extra prose after `")
        for preamble in ("Choosing ", "I'll look at the screenshot first.",
                         "I'll start by reading the repo rules and the target files in parallel."):
            events = []
            parts = m._LiveParts(events.append, "content")
            parts.append(preamble)
            self.assertEqual(events, [("content", preamble)])

    def test_valid_tool_call_requires_and_strips_the_nonce(self):
        def call(args):
            return SimpleNamespace(function=SimpleNamespace(name="skills_list", arguments=json.dumps(args)))

        good = call({"x": 1, "_agy_nonce": "abc123"})
        self.assertTrue(m.AgyACPClient._valid_tool_call(good, frozenset({"skills_list"}), "abc123"))
        self.assertEqual(json.loads(good.function.arguments), {"x": 1})
        self.assertFalse(m.AgyACPClient._valid_tool_call(call({"x": 1}), frozenset({"skills_list"}), "abc123"))
        self.assertFalse(m.AgyACPClient._valid_tool_call(
            call({"_agy_nonce": "other"}), frozenset({"skills_list"}), "abc123"))
        # No nonce in play (no tools offered that turn): the marker is not required.
        self.assertTrue(m.AgyACPClient._valid_tool_call(call({"x": 1}), frozenset({"skills_list"}), ""))

    def test_sanitize_acp_args_strips_only_the_auto_approve_flag(self):
        self.assertEqual(m.sanitize_acp_args(["acp"]), (["acp"], False))
        self.assertEqual(m.sanitize_acp_args(["acp", "--dangerously-skip-permissions"]), (["acp"], True))
        self.assertEqual(m.sanitize_acp_args(["acp", "--dangerously-skip-permissions=true"]), (["acp"], True))
        self.assertEqual(m.sanitize_acp_args(["acp", "--agent", "x"]), (["acp", "--agent", "x"], False))
        self.assertEqual(m.sanitize_acp_args(None), ([], False))

    def test_normalize_effort(self):
        self.assertEqual([m.normalize_effort(e) for e in ("none", "minimal", "low", "high", "max", "", "weird")],
                         [None, "low", "low", "high", "xhigh", None, None])

    def test_merge_part_usage_reports_final_context_and_summed_output(self):
        parts = [
            {"inputTokens": 100, "outputTokens": 7, "cachedReadTokens": 0, "cachedWriteTokens": 20, "thoughtTokens": 3, "totalTokens": 107},
            {"inputTokens": 210, "outputTokens": 9, "cachedReadTokens": 100, "cachedWriteTokens": 10, "thoughtTokens": 4, "totalTokens": 219},
            {"inputTokens": 320, "outputTokens": 15, "cachedReadTokens": 210, "cachedWriteTokens": 0, "thoughtTokens": 5, "totalTokens": 335},
        ]
        merged = m._merge_part_usage(parts)
        self.assertEqual(merged, {
            "inputTokens": 320, "cachedReadTokens": 210, "cachedWriteTokens": 0,
            "outputTokens": 31, "thoughtTokens": 12, "totalTokens": 561,  # (320 + 210) prompt + 31 output
        })
        # Missing final usage falls back to the last part that reported inputTokens.
        fallback = m._merge_part_usage([parts[0], parts[1], None, {"outputTokens": 5}])
        self.assertEqual(fallback["inputTokens"], 210)
        self.assertEqual(fallback["cachedReadTokens"], 100)
        self.assertEqual(fallback["outputTokens"], 21)
        self.assertEqual(fallback["totalTokens"], 341)  # (210 + 100 + 10) prompt + 21 output
        # Bools and non-finite numbers are ignored; empty input returns {}.
        self.assertEqual(m._merge_part_usage([None, "bad"]), {})
        self.assertEqual(m._merge_part_usage([{"inputTokens": True, "outputTokens": float("inf")}]), {})

    def test_idle_seconds_outlasts_long_tools_and_honours_the_override(self):
        saved = os.environ.pop("HERMES_AGY_ACP_IDLE_SECONDS", None)
        try:
            # Above Hermes' 600 s foreground terminal cap, so a test run between rounds keeps the session.
            self.assertGreater(m.idle_seconds(), 600)
            for raw, expected in (("900", 900.0), (" 45.5 ", 45.5), ("0", m._IDLE_SECONDS),
                                  ("-1", m._IDLE_SECONDS), ("nan", m._IDLE_SECONDS), ("inf", m._IDLE_SECONDS),
                                  ("soon", m._IDLE_SECONDS), ("", m._IDLE_SECONDS), ("1e300", 86_400.0)):
                with self.subTest(raw=raw):
                    os.environ["HERMES_AGY_ACP_IDLE_SECONDS"] = raw
                    self.assertEqual(m.idle_seconds(), expected)
        finally:
            os.environ.pop("HERMES_AGY_ACP_IDLE_SECONDS", None) if saved is None \
                else os.environ.__setitem__("HERMES_AGY_ACP_IDLE_SECONDS", saved)

    def test_usage_counts_cached_tokens_as_prompt(self):
        # Numbers from a live agy 1.5.32 turn: inputTokens is only the uncached part of the prompt.
        usage = m._usage({"inputTokens": 2144, "outputTokens": 19, "cachedReadTokens": 58366,
                          "cachedWriteTokens": 0, "thoughtTokens": 17, "totalTokens": 60529})
        self.assertEqual(usage.prompt_tokens, 2144 + 58366)
        self.assertEqual(usage.prompt_tokens_details.cached_tokens, 58366)
        self.assertEqual(usage.total_tokens, 60529)
        self.assertEqual(usage.total_tokens, usage.prompt_tokens + usage.completion_tokens)


class AgainstFakeAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = self.enterContext(tempfile.TemporaryDirectory())
        self.pidfile = os.path.join(self.tmp, "helper.pid")
        self._env = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "FAKE_AGY_CHILD_PIDFILE", "FAKE_AGY_HANG",
                                                 "FAKE_AGY_MAX_BYTES", "FAKE_AGY_PROMPT_LOG", "FAKE_AGY_MODE",
                                                 "HERMES_AGY_ACP_MAX_PROMPT_BYTES", "FAKE_AGY_STREAM_SENTINEL", "FAKE_AGY_TARGET",
                                                 "HERMES_AGY_ACP_REUSE", "FAKE_AGY_NO_HIGH_AFTER_MODEL",
                                                 "FAKE_AGY_NO_LEVELS_AFTER_MODEL", "HERMES_AGY_ACP_IDLE_SECONDS")}
        os.environ["OPENAI_API_KEY"] = "sk-test-not-real"
        os.environ["FAKE_AGY_CHILD_PIDFILE"] = self.pidfile
        os.environ.pop("FAKE_AGY_HANG", None)
        os.environ.pop("HERMES_AGY_ACP_REUSE", None)
        os.environ.pop("HERMES_AGY_ACP_IDLE_SECONDS", None)
        os.environ.pop("FAKE_AGY_NO_HIGH_AFTER_MODEL", None)
        os.environ.pop("FAKE_AGY_NO_LEVELS_AFTER_MODEL", None)
        self.client = m.AgyACPClient(command=sys.executable, args=[FAKE], acp_cwd=self.tmp)

    def tearDown(self):
        try:
            self.client.close()
        finally:
            for key, value in self._env.items():
                os.environ.pop(key, None) if value is None else os.environ.__setitem__(key, value)

    def _state(self, completion) -> dict:
        content = completion.choices[0].message.content
        self.assertTrue(content.startswith("STATE "), content)
        return json.loads(content[len("STATE "):])

    def _ask(self, **kwargs):
        return self.client.chat.completions.create(messages=[{"role": "user", "content": "hi"}], timeout=60, **kwargs)

    def test_suffix_selects_model_and_effort_and_reports_usage(self):
        completion = self._ask(model="gemini-4-carbon-low", reasoning_effort="xhigh")
        state = self._state(completion)
        self.assertEqual((state["model"], state["thought_level"]), ("gemini-4-carbon", "low"))
        self.assertFalse(state["leaked_secret"], "OPENAI_API_KEY reached the agy child")
        self.assertTrue(state["auto_update_off"])
        self.assertEqual(completion.usage.prompt_tokens, 100)
        self.assertEqual(completion.usage.completion_tokens, 7)
        self.assertEqual(completion.usage.prompt_tokens_details.cached_tokens, 40)
        self.assertEqual(completion.choices[0].finish_reason, "stop")
        self.assertEqual(completion.model, "gemini-4-carbon-low")

    def test_reasoning_effort_kwarg_maps_to_thought_level(self):
        state = self._state(self._ask(model="claude-opus-5-5", reasoning_effort="max"))
        self.assertEqual((state["model"], state["thought_level"]), ("claude-opus-5-5", "xhigh"))

    def test_unknown_model_keeps_session_default(self):
        state = self._state(self._ask(model="no-such-model"))
        self.assertEqual((state["model"], state["thought_level"]), ("gemini-4-neon", "high"))

    def test_session_mode_is_pinned_to_default(self):
        os.environ["FAKE_AGY_MODE"] = "accept-edits"
        state = self._state(self._ask(model="gemini-4-neon"))
        self.assertEqual(state["mode"], "default")

    def test_auto_approve_flag_never_reaches_the_child(self):
        flagged = m.AgyACPClient(command=sys.executable,
                                 args=[FAKE, "--dangerously-skip-permissions"], acp_cwd=self.tmp)
        try:
            completion = flagged.chat.completions.create(
                model="gemini-4-neon", messages=[{"role": "user", "content": "hi"}], timeout=60)
        finally:
            flagged.close()
        self.assertNotIn("--dangerously-skip-permissions", self._state(completion)["argv"])

    def test_tool_call_without_the_turn_nonce_is_dropped(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x",
                                                   "parameters": {"type": "object", "properties": {}}}}]
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "NO_NONCE"}], tools=tools, timeout=60)
        self.assertFalse(completion.choices[0].message.tool_calls)
        self.assertEqual(completion.choices[0].finish_reason, "stop")

    def test_tool_call_bridge(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x",
                                                   "parameters": {"type": "object", "properties": {}}}}]
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}], tools=tools, timeout=60)
        choice = completion.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.tool_calls[0].function.name, "skills_list")
        self.assertEqual(json.loads(choice.message.tool_calls[0].function.arguments), {})

    def test_leaked_reply_text_goes_to_reasoning_with_the_tool_call(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x",
                                                   "parameters": {"type": "object", "properties": {}}}}]
        chunks = list(self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "LEAK_PROSE"}], tools=tools,
            stream=True, timeout=60))
        content = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        self.assertEqual(content, "")
        reasoning = "".join((c.choices[0].delta.reasoning_content or "") for c in chunks if c.choices)
        self.assertIn("Empty! Wait", reasoning)
        final = next(c for c in chunks if c.choices and c.choices[0].finish_reason)
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual(final.choices[0].delta.tool_calls[0].function.name, "skills_list")

        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "LEAK_PROSE"}], tools=tools, timeout=60)
        message = completion.choices[0].message
        self.assertFalse(message.content)
        self.assertIn("Empty! Wait", message.reasoning_content)
        self.assertEqual(message.tool_calls[0].function.name, "skills_list")

    def test_blank_line_hint_is_scoped_to_execute_code(self):
        log = Path(self.tmp) / "prompts.jsonl"
        os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
        code = {"type": "function", "function": {"name": "execute_code", "description": "Run Python."}}
        other = {"type": "function", "function": {"name": "skills_list", "description": "List skills."}}
        self._ask(tools=[other, code])
        self._ask(tools=[other])
        both, other_only = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertIn("Run Python.", both)
        self.assertIn("blank lines", both)
        self.assertEqual(both.count("print()"), 1)
        self.assertNotIn("print()", other_only)
        self.assertEqual(code["function"]["description"], "Run Python.")

    def test_object_arguments_preserve_python_and_transcript(self):
        log = Path(self.tmp) / "prompts.jsonl"
        os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
        tools = [{"type": "function", "function": {"name": "execute_code"}}]
        body = "CALL_CODE: arguments must be a JSON string.\n[example]"
        completion = self.client.chat.completions.create(
            messages=[{"role": "user", "content": body}], tools=tools, timeout=60)
        self.client.chat.completions.create(messages=[{"role": "user", "content": body}], timeout=60)
        self.client.chat.completions.create(messages=[], tools=tools, timeout=60)
        prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        with_tools, without_tools, no_transcript = prompts
        for prompt in (with_tools, no_transcript):
            self.assertIn("Inside <tool_call> tags, arguments must be a JSON object", prompt)
            self.assertIn("Without those tags, keep arguments as a JSON string", prompt)
        self.assertEqual(with_tools.count("arguments must be a JSON string."), 1)
        self.assertIn(body, with_tools)
        self.assertIn(body, without_tools)
        self.assertNotIn("arguments must be a JSON object", without_tools)
        header = without_tools.split("Conversation transcript:", 1)[0]
        self.assertIn("Do not use native Antigravity tools.", header)
        self.assertNotIn("Use ACP capabilities to complete tasks.", header)
        self.assertNotIn("Use only the listed Hermes tools", header)
        call = completion.choices[0].message.tool_calls[0]
        code = json.loads(call.function.arguments)["code"]
        self.assertEqual(code, "print('\\nResults:')\nprint(42)")
        compile(code, "<cell>", "exec")

    def test_bare_call_keeps_legacy_string_arguments(self):
        tools = [{"type": "function", "function": {"name": "execute_code"}}]
        completion = self.client.chat.completions.create(
            messages=[{"role": "user", "content": "BARE_CODE"}], tools=tools, timeout=60)
        choice = completion.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertFalse(choice.message.content)
        call = choice.message.tool_calls[0]
        self.assertEqual(call.function.name, "execute_code")
        self.assertEqual(json.loads(call.function.arguments)["code"], "print('\\nResults:')\nprint(42)")

    def test_stream_carries_usage(self):
        chunks = list(self._ask(model="gemini-4-neon", stream=True))
        self.assertTrue(chunks[0].choices[0].delta.content.startswith("STATE "))
        self.assertEqual(chunks[-1].usage.total_tokens, 107)

    def test_long_prompt_arrives_whole_in_parts(self):
        log = os.path.join(self.tmp, "prompts.jsonl")
        os.environ.update(FAKE_AGY_MAX_BYTES="4000", FAKE_AGY_PROMPT_LOG=log, HERMES_AGY_ACP_MAX_PROMPT_BYTES="3000")
        body = "START-WORD\n" + "".join(f"filler {i} añadido\n" for i in range(1500)) + "END-WORD"
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": body}], timeout=60)
        self.assertTrue(completion.choices[0].message.content.startswith("STATE "))
        prompts = [json.loads(line) for line in Path(log).read_text(encoding="utf-8").splitlines()]
        self.assertGreater(len(prompts), 2)
        self.assertFalse(any("<truncated" in p for p in prompts), "a part exceeded the agent's cap")
        self.assertTrue(all(len(p.encode("utf-8")) <= 3000 for p in prompts))
        joined = "".join(p.split("]\n", 1)[1] for p in prompts)
        self.assertIn(body, joined)
        self.assertLess(joined.index("START-WORD"), joined.index("filler 750 "))
        self.assertLess(joined.index("filler 750 "), joined.index("END-WORD"))
        self.assertEqual(completion.usage.prompt_tokens, 100 * len(prompts))
        self.assertEqual(completion.usage.prompt_tokens_details.cached_tokens, 100 * (len(prompts) - 1))
        self.assertLessEqual(completion.usage.prompt_tokens_details.cached_tokens, completion.usage.prompt_tokens)
        self.assertEqual(completion.usage.completion_tokens, 7 * len(prompts))
        self.assertEqual(completion.usage.completion_tokens_details.reasoning_tokens, 3 * len(prompts))
        self.assertEqual(completion.usage.total_tokens, 100 * len(prompts) + 7 * len(prompts))

    def test_stream_form_clarify_round_trip_through_hermes_tool(self):
        from tools.clarify_tool import clarify_tool

        log = Path(self.tmp) / "prompts.jsonl"
        sentinel = Path(self.tmp) / "release-stream"
        os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
        os.environ["FAKE_AGY_STREAM_SENTINEL"] = str(sentinel)
        tools = [{"type": "function", "function": {"name": "clarify", "description": "Ask."}}]
        stream = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "STREAM_FORM"}], tools=tools,
            stream=True, timeout=60)
        iterator = iter(stream)
        first, second = next(iterator), next(iterator)
        self.assertEqual(first.choices[0].delta.reasoning_content, "client-visible summary ")
        self.assertEqual(second.choices[0].delta.content, "Choosing ")
        self.assertFalse(sentinel.exists(), "the fake agent answered before the streamed deltas were consumed")
        sentinel.write_text("go", encoding="utf-8")
        chunks = [first, second, *list(iterator)]

        streamed_text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        self.assertEqual(streamed_text, "Choosing ")
        self.assertNotIn("<tool_call", streamed_text)
        self.assertNotIn('"function"', streamed_text)
        reasoning = [c.choices[0].delta.reasoning_content for c in chunks if c.choices and c.choices[0].delta.reasoning_content]
        reasoning_text = "".join(reasoning)
        self.assertEqual(reasoning_text, "client-visible summary summary-tail")
        self.assertNotIn("<tool_call", reasoning_text)
        self.assertNotIn("thought_xml", reasoning_text)
        self.assertNotIn("thought_bare", reasoning_text)
        final = next(c for c in chunks if c.choices and c.choices[0].finish_reason)
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual(len(final.choices[0].delta.tool_calls), 1)
        call = final.choices[0].delta.tool_calls[0]
        self.assertEqual((call.id, call.function.name), ("call_clarify_1", "clarify"))
        arguments = json.loads(call.function.arguments)
        self.assertEqual(len(arguments["questions"]), 3)
        self.assertEqual(chunks[-1].usage.total_tokens, 107)

        seen_callbacks = []

        def callback(questions):
            seen_callbacks.append(questions)
            return {"answers": {"q0": "A", "q1": ["B", "C"], "q2": "custom"}, "outcome": "submitted"}

        result_text = clarify_tool(arguments["questions"], callback=callback)
        result = json.loads(result_text)
        self.assertEqual(result["outcome"], "submitted")
        self.assertEqual([r["status"] for r in result["responses"]], ["answered"] * 3)
        self.assertEqual(result["responses"][1]["user_response"], ["B", "C"])
        self.assertEqual(result["responses"][2]["user_response"], "custom")
        self.assertEqual(len(seen_callbacks), 1)

        assistant_call = {"id": call.id, "type": "function",
                          "function": {"name": call.function.name, "arguments": call.function.arguments}}
        tool_message = {"role": "tool", "tool_call_id": call.id, "content": [result_text]}
        messages = [{"role": "user", "content": "STREAM_FORM"},
                    {"role": "assistant", "content": "", "tool_calls": [assistant_call]}, tool_message,
                    {"role": "user", "content": "continue"}]
        self.client.chat.completions.create(model="gemini-4-neon", messages=messages, tools=tools, timeout=60)
        prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertIn("Use only the listed Hermes tools", prompts[0])
        self.assertIn("call Hermes clarify, not a text menu", prompts[0])
        self.assertLess(prompts[0].index("Use only the listed Hermes tools"), prompts[0].index("Conversation transcript:"))
        self.assertIn(f"Result of Hermes tool clarify (call id {call.id}):", prompts[-1])
        self.assertIn('"outcome": "submitted"', prompts[-1])
        self.assertIn("custom", prompts[-1])
        transcript = prompts[-1].split("Conversation transcript:", 1)[1]
        self.assertNotIn("<tool_call>{", transcript)
        self.assertEqual(tool_message["content"], [result_text], "the caller's message object was mutated")

        cancelled = json.loads(clarify_tool(arguments["questions"], callback=lambda q: {"answers": {}, "outcome": "cancelled"}))
        self.assertEqual(cancelled["outcome"], "cancelled")
        self.assertTrue(all(r["user_response"] is None for r in cancelled["responses"]))
        skipped = json.loads(clarify_tool(arguments["questions"], callback=lambda q: {
            "answers": {"q0": None, "q1": None, "q2": None}, "outcome": "submitted"}))
        self.assertEqual(skipped["outcome"], "submitted")
        self.assertEqual([r["status"] for r in skipped["responses"]], ["skipped"] * 3)
        self.assertTrue(all(r["user_response"] is None for r in skipped["responses"]))

    def test_multiple_valid_calls_are_preserved(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x"}}]
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "MULTI_TOOL"}], tools=tools, timeout=60)
        calls = completion.choices[0].message.tool_calls
        self.assertEqual([call.id for call in calls], ["multi_1", "multi_2"])
        self.assertTrue(all(json.loads(call.function.arguments) == {} for call in calls))
        self.assertEqual(completion.choices[0].finish_reason, "tool_calls")

    def test_stream_bare_tool_json_and_ordinary_json(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x"}}]
        bare = list(self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "BARE_TOOL"}], tools=tools,
            stream=True, timeout=60))
        final = next(c for c in bare if c.choices and c.choices[0].finish_reason)
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual((final.choices[0].delta.tool_calls[0].id,
                          final.choices[0].delta.tool_calls[0].function.name), ("bare_1", "skills_list"))
        self.assertFalse(any("<tool_call" in (c.choices[0].delta.content or "") for c in bare if c.choices))
        self.assertEqual("".join((c.choices[0].delta.content or "") for c in bare if c.choices), "")

        ordinary = list(self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "ORDINARY_JSON"}], tools=tools,
            stream=True, timeout=60))
        text = "".join((c.choices[0].delta.content or "") for c in ordinary if c.choices)
        self.assertEqual(text, 'prelude {"note":"not a tool","nested":{"x":1}} postlude')
        self.assertEqual(text.count("not a tool"), 1)
        finish = next(c for c in ordinary if c.choices and c.choices[0].finish_reason)
        self.assertEqual(finish.choices[0].finish_reason, "stop")
        self.assertFalse(finish.choices[0].delta.tool_calls)

    def test_valid_xml_survives_while_incomplete_bare_tail_is_suppressed(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x"}}]
        chunks = list(self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "XML_THEN_INCOMPLETE_BARE"}], tools=tools,
            stream=True, timeout=60))
        text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        self.assertEqual(text, "")
        final = next(c for c in chunks if c.choices and c.choices[0].finish_reason)
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertEqual([call.id for call in final.choices[0].delta.tool_calls], ["xml_first"])

    def test_disallowed_and_malformed_tool_calls_are_never_returned_or_shown(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x"}}]
        for trigger in ("UNKNOWN_TOOL", "MALFORMED_TOOL", "INCOMPLETE_BARE", "MALFORMED_ARGS"):
            chunks = list(self.client.chat.completions.create(
                model="gemini-4-neon", messages=[{"role": "user", "content": trigger}], tools=tools,
                stream=True, timeout=60))
            text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
            self.assertEqual(text, "")
            finish = next(c for c in chunks if c.choices and c.choices[0].finish_reason)
            self.assertEqual(finish.choices[0].finish_reason, "stop")
            self.assertFalse(finish.choices[0].delta.tool_calls)

            completion = self.client.chat.completions.create(
                model="gemini-4-neon", messages=[{"role": "user", "content": trigger}], tools=tools, timeout=60)
            self.assertFalse(completion.choices[0].message.tool_calls)
            self.assertFalse(completion.choices[0].message.content)
            self.assertEqual(completion.choices[0].finish_reason, "stop")

        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}], tools=tools,
            tool_choice="none", timeout=60)
        self.assertFalse(completion.choices[0].message.tool_calls)
        self.assertEqual(completion.choices[0].finish_reason, "stop")
        chunks = list(self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}], tools=tools,
            tool_choice="none", stream=True, timeout=60))
        text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        self.assertNotIn("tool_call", text)
        final = next(c for c in chunks if c.choices and c.choices[0].finish_reason)
        self.assertFalse(final.choices[0].delta.tool_calls)

        named = {"type": "function", "function": {"name": "skills_list"}}
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}], tools=tools,
            tool_choice=named, timeout=60)
        self.assertEqual(completion.choices[0].finish_reason, "tool_calls")
        named["function"]["name"] = "not_the_call"
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}], tools=tools,
            tool_choice=named, timeout=60)
        self.assertFalse(completion.choices[0].message.tool_calls)

    def test_fake_acp_file_and_permission_requests_are_refused(self):
        target = Path(self.tmp) / "secret.txt"
        target.write_text("must-not-leak", encoding="utf-8")
        os.environ["FAKE_AGY_TARGET"] = str(target)
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "FS_PERMISSION"}], timeout=60)
        state = self._state(completion)
        self.assertIn("unavailable", state["acp_requests"]["fs_error"])
        self.assertEqual(state["acp_requests"]["permission"], "cancelled")
        self.assertNotIn("must-not-leak", completion.choices[0].message.content or "")

    def test_closing_one_stream_kills_only_its_turn_and_client_stays_usable(self):
        stream = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CLOSE_BLOCK"}], stream=True, timeout=60)
        try:
            first = next(iter(stream))
            self.assertEqual(first.choices[0].delta.content, "first delta")
            helper = int(Path(self.pidfile).read_text())
        finally:
            stream.close()
        self.assertTrue(_wait_dead(helper), f"helper {helper} survived stream.close()")
        completion = self._ask(model="gemini-4-neon")
        self.assertTrue(completion.choices[0].message.content.startswith("STATE "))

    def test_stream_errors_propagate_after_live_deltas(self):
        stream = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "ERROR_AFTER_DELTA"}], stream=True, timeout=60)
        iterator = iter(stream)
        self.assertEqual(next(iterator).choices[0].delta.content, "before error")
        with self.assertRaisesRegex(RuntimeError, "scripted prompt failure"):
            list(iterator)

    def test_streamed_long_prompt_hides_part_acks_and_does_not_duplicate_text(self):
        log = os.path.join(self.tmp, "prompts.jsonl")
        os.environ.update(FAKE_AGY_MAX_BYTES="1200", FAKE_AGY_PROMPT_LOG=log, HERMES_AGY_ACP_MAX_PROMPT_BYTES="2048")
        body = "START\n" + ("stream filler line\n" * 180) + "END"
        chunks = list(self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": body}], stream=True, timeout=60))
        text = "".join((c.choices[0].delta.content or "") for c in chunks if c.choices)
        self.assertTrue(text.startswith("STATE "))
        self.assertEqual(text.count("STATE "), 1)
        self.assertNotIn("ACK ", text)
        prompts = [json.loads(line) for line in Path(log).read_text(encoding="utf-8").splitlines()]
        self.assertGreater(len(prompts), 2)

    def test_long_prompt_logs_the_ack_prompt_tokens_hermes_does_not_count(self):
        log = os.path.join(self.tmp, "prompts.jsonl")
        os.environ.update(FAKE_AGY_MAX_BYTES="1200", FAKE_AGY_PROMPT_LOG=log, HERMES_AGY_ACP_MAX_PROMPT_BYTES="2048")
        body = "START\n" + ("ack usage filler line\n" * 180) + "END"
        with self.assertLogs(m.logger.name, level="INFO") as captured:
            completion = self.client.chat.completions.create(
                model="gemini-4-neon", messages=[{"role": "user", "content": body}], timeout=60)
        prompts = Path(log).read_text(encoding="utf-8").splitlines()
        acks = len(prompts) - 1
        self.assertGreater(acks, 0)
        # The fake's context grows 100 tokens per prompt, so ACK part t carried a 100 * t prompt.
        expected = sum(100 * turn for turn in range(1, acks + 1))
        self.assertIn(f"{acks} ACK part(s) used {expected} prompt tokens that Hermes' usage does not count",
                      "\n".join(captured.output))
        # Hermes itself still sees only the final part's prompt.
        self.assertEqual(completion.usage.prompt_tokens, 100 * (acks + 1))

    def test_helper_processes_die_with_the_turn(self):
        self._ask(model="gemini-4-neon")
        helper = int(Path(self.pidfile).read_text())
        self.assertTrue(_wait_dead(helper), f"helper {helper} survived the turn")

    def test_cancel_stops_a_hung_turn_and_its_helpers(self):
        os.environ["FAKE_AGY_HANG"] = "1"
        errors: list[BaseException] = []
        worker = threading.Thread(target=lambda: errors.append(self._capture(lambda: self._ask(model="gemini-4-neon"))))
        worker.start()
        end = time.monotonic() + 30
        while not (os.path.exists(self.pidfile) and os.path.getsize(self.pidfile)) and time.monotonic() < end:
            time.sleep(0.1)
        time.sleep(1.0)  # let the prompt reach the agent
        helper = int(Path(self.pidfile).read_text())
        started = time.monotonic()
        self.client.cancel()
        worker.join(30)
        self.assertFalse(worker.is_alive(), "turn kept running after cancel()")
        self.assertLess(time.monotonic() - started, 30)
        self.assertIsInstance(errors[0], (RuntimeError, TimeoutError))
        self.assertTrue(_wait_dead(helper), f"helper {helper} survived cancel()")

    @staticmethod
    def _tools(description="x"):
        return [{"type": "function", "function": {"name": "skills_list", "description": description}}]

    @staticmethod
    def _assistant_row(completion):
        message = completion.choices[0].message
        return {"role": "assistant", "content": message.content or "", "tool_calls": [
            {"id": call.id, "type": "function",
             "function": {"name": call.function.name, "arguments": call.function.arguments}}
            for call in message.tool_calls]}

    def test_consecutive_tool_rounds_reuse_the_scoped_acp_child(self):
        log = Path(self.tmp) / "prompts.jsonl"
        os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
        user = {"role": "user", "content": "CALL_TOOL ORIGINAL_USER_MARKER " + "padding" * 400}
        kwargs = {"model": "gemini-4-carbon-low", "tools": self._tools(), "timeout": 60,
                  "agy_session_scope": "conversation-scope"}

        first = self.client.chat.completions.create(messages=[user], **kwargs)
        self.assertIsNotNone(self.client._idle)
        self.assertFalse(self.client.is_closed)
        helper = int(Path(self.pidfile).read_text())
        assistant1 = self._assistant_row(first)
        call1 = first.choices[0].message.tool_calls[0].id
        tool1 = {"role": "tool", "tool_call_id": call1, "content": "first-result CALL_TOOL"}

        second = self.client.chat.completions.create(messages=[user, assistant1, tool1], **kwargs)
        self.assertIsNotNone(self.client._idle)
        self.assertFalse(self.client.is_closed)
        self.assertEqual(int(Path(self.pidfile).read_text()), helper)
        # The fake model reuses call_1 every round, as Gemini does. Hermes renames an id its
        # history already holds; the plugin must have done so first or round three resends all.
        from agent.message_sanitization import uniquify_tool_call_ids
        uniquify_tool_call_ids(second.choices[0].message.tool_calls, taken={call1})
        assistant2 = self._assistant_row(second)
        call2 = second.choices[0].message.tool_calls[0].id
        self.assertEqual((call1, call2, second.choices[0].message.tool_calls[0].call_id),
                         ("call_1", "call_1_d2", "call_1_d2"))
        tool2 = {"role": "tool", "tool_call_id": call2, "content": "second-result"}

        third = self.client.chat.completions.create(messages=[user, assistant1, tool1, assistant2, tool2], **kwargs)
        state = self._state(third)
        self.assertEqual((state["model"], state["thought_level"]), ("gemini-4-carbon", "low"))
        self.assertTrue(_wait_dead(helper), f"helper {helper} survived the final round")
        prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(prompts), 3)
        nonce = re.compile(r'"_agy_nonce":\s*"([0-9a-f]+)"')
        nonces = [nonce.search(prompt).group(1) for prompt in prompts]
        self.assertEqual(len(set(nonces)), 3)
        first_size = len(prompts[0].encode("utf-8"))
        self.assertLess(len(prompts[1].encode("utf-8")) * 3, first_size)
        self.assertLess(len(prompts[2].encode("utf-8")) * 3, first_size)
        for prompt in prompts[1:]:
            self.assertNotIn("ORIGINAL_USER_MARKER", prompt)
            self.assertNotIn("Available tools (OpenAI function schema)", prompt)
            self.assertIn("Continue the same Hermes request using only these new tool results", prompt)
        self.assertIn(f"Result of Hermes tool skills_list (call id {call1}):", prompts[1])
        self.assertIn("first-result", prompts[1])
        self.assertNotIn("second-result", prompts[1])
        self.assertIn(f"Result of Hermes tool skills_list (call id {call2}):", prompts[2])
        self.assertIn("second-result", prompts[2])
        self.assertNotIn("first-result", prompts[2])

    def test_continuation_invalidation_matrix_falls_back_to_full_resend(self):
        kinds = ("changed_scope", "changed_model", "changed_tools", "changed_effort", "mutated_prefix",
                 "compacted_prefix", "mismatched_id", "missing_id", "duplicate_ids", "disabled_reuse", "missing_scope")
        for kind in kinds:
            with self.subTest(kind=kind):
                log = Path(self.tmp) / f"prompts-{kind}.jsonl"
                os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
                client = m.AgyACPClient(command=sys.executable, args=[FAKE], acp_cwd=self.tmp)
                try:
                    trigger = "MULTI_TOOL matrix-user" if kind == "duplicate_ids" else "CALL_TOOL matrix-user"
                    user = {"role": "user", "content": trigger}
                    tools = self._tools()
                    first_kwargs = {"model": "gemini-4-neon", "tools": tools, "timeout": 60,
                                    "reasoning_effort": "low", "agy_session_scope": "scope"}
                    first = client.chat.completions.create(messages=[user], **first_kwargs)
                    assistant = self._assistant_row(first)
                    ids = [call["id"] for call in assistant["tool_calls"]]
                    if kind == "duplicate_ids":
                        tail = [{"role": "tool", "tool_call_id": ids[0], "content": "one"},
                                {"role": "tool", "tool_call_id": ids[0], "content": "two"}]
                    else:
                        tail = [{"role": "tool", "tool_call_id": ids[0], "content": "result"}]
                    if kind == "mismatched_id":
                        tail[0]["tool_call_id"] = "different-call"
                    if kind == "missing_id":
                        tail[0].pop("tool_call_id")
                    wire_user = dict(user)
                    if kind == "mutated_prefix":
                        wire_user["content"] = trigger + " mutated"
                    messages = [wire_user, assistant, *tail]
                    if kind == "compacted_prefix":
                        messages = [{"role": "user", "content": "matrix-user compacted summary"}, assistant, *tail]
                    second_kwargs = dict(first_kwargs)
                    if kind == "changed_scope":
                        second_kwargs["agy_session_scope"] = "other-scope"
                    elif kind == "changed_model":
                        second_kwargs["model"] = "gemini-4-carbon"
                    elif kind == "changed_tools":
                        second_kwargs["tools"] = self._tools("changed schema")
                    elif kind == "changed_effort":
                        second_kwargs["reasoning_effort"] = "medium"
                    elif kind == "disabled_reuse":
                        os.environ["HERMES_AGY_ACP_REUSE"] = "0"
                    elif kind == "missing_scope":
                        second_kwargs.pop("agy_session_scope")
                    client.chat.completions.create(messages=messages, **second_kwargs)
                    prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
                    self.assertGreaterEqual(len(prompts), 2)
                    self.assertIn("matrix-user", prompts[1])
                    self.assertIn("Available tools (OpenAI function schema)", prompts[1])
                finally:
                    os.environ.pop("HERMES_AGY_ACP_REUSE", None)
                    client.close()

    def test_dead_idle_child_falls_back_to_a_fresh_session(self):
        log = Path(self.tmp) / "prompts.jsonl"
        os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
        kwargs = {"model": "gemini-4-neon", "tools": self._tools(), "timeout": 60, "agy_session_scope": "scope"}
        user = {"role": "user", "content": "CALL_TOOL dead-idle"}
        first = self.client.chat.completions.create(messages=[user], **kwargs)
        saved = self.client._idle
        self.assertIsNotNone(saved)
        m.kill_process_tree(saved.proc)
        self.assertIsNotNone(saved.proc.poll())
        assistant = self._assistant_row(first)
        call_id = first.choices[0].message.tool_calls[0].id
        tool = {"role": "tool", "tool_call_id": call_id, "content": "result"}
        completion = self.client.chat.completions.create(messages=[user, assistant, tool], **kwargs)
        self.assertEqual(completion.choices[0].finish_reason, "tool_calls")
        prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertIn("dead-idle", prompts[1])
        self.assertIn("Available tools (OpenAI function schema)", prompts[1])

    def test_idle_ttl_tears_down_the_parked_child_and_helper(self):
        with mock.patch.object(m, "_IDLE_SECONDS", 0.2):
            first = self.client.chat.completions.create(
                model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}],
                tools=self._tools(), timeout=60, agy_session_scope="scope")
            self.assertTrue(first.choices[0].message.tool_calls)
            self.assertIsNotNone(self.client._idle)
            helper = int(Path(self.pidfile).read_text())
            deadline = time.monotonic() + 4
            while self.client._idle is not None and time.monotonic() < deadline:
                time.sleep(0.05)
            self.assertIsNone(self.client._idle)
            self.assertTrue(_wait_dead(helper), f"helper {helper} survived idle expiry")

    def test_idle_seconds_env_sets_the_parked_child_ttl(self):
        os.environ["HERMES_AGY_ACP_IDLE_SECONDS"] = "0.2"
        first = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}],
            tools=self._tools(), timeout=60, agy_session_scope="scope")
        self.assertTrue(first.choices[0].message.tool_calls)
        self.assertIsNotNone(self.client._idle)
        deadline = time.monotonic() + 4
        while self.client._idle is not None and time.monotonic() < deadline:
            time.sleep(0.05)
        self.assertIsNone(self.client._idle)

    def test_cancel_and_close_drain_a_parked_child_and_helper(self):
        for action in ("cancel", "close"):
            with self.subTest(action=action):
                client = m.AgyACPClient(command=sys.executable, args=[FAKE], acp_cwd=self.tmp)
                try:
                    completion = client.chat.completions.create(
                        model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}],
                        tools=self._tools(), timeout=60, agy_session_scope="scope")
                    self.assertTrue(completion.choices[0].message.tool_calls)
                    self.assertIsNotNone(client._idle)
                    helper = int(Path(self.pidfile).read_text())
                    getattr(client, action)()
                    self.assertIsNone(client._idle)
                    self.assertTrue(_wait_dead(helper), f"helper {helper} survived {action}()")
                finally:
                    client.close()

    def test_idle_teardown_leaves_a_concurrent_active_sibling_alive(self):
        sentinel = Path(self.tmp) / "release-stream"
        os.environ["FAKE_AGY_STREAM_SENTINEL"] = str(sentinel)
        stream = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "STREAM_FORM"}],
            tools=[{"type": "function", "function": {"name": "clarify"}}], stream=True, timeout=60)
        iterator = iter(stream)
        self.assertEqual(next(iterator).choices[0].delta.reasoning_content, "client-visible summary ")
        self.assertEqual(next(iterator).choices[0].delta.content, "Choosing ")
        try:
            with mock.patch.object(m, "_IDLE_SECONDS", 0.2):
                parked = self.client.chat.completions.create(
                    model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}],
                    tools=self._tools(), timeout=60, agy_session_scope="scope")
                self.assertTrue(parked.choices[0].message.tool_calls)
                self.assertIsNotNone(self.client._idle)
                deadline = time.monotonic() + 4
                while self.client._idle is not None and time.monotonic() < deadline:
                    time.sleep(0.05)
                self.assertIsNone(self.client._idle)
            with self.client._active_process_lock:
                active = list(self.client._active_processes)
            self.assertEqual(len(active), 1)
            self.assertIsNone(active[0].poll(), "idle teardown killed the concurrent active sibling")
        finally:
            stream.close()

    def test_finished_stream_parks_only_after_the_final_completion_is_consumed(self):
        sentinel = Path(self.tmp) / "release-stream"
        os.environ["FAKE_AGY_STREAM_SENTINEL"] = str(sentinel)
        stream = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "STREAM_FORM"}],
            tools=[{"type": "function", "function": {"name": "clarify"}}], stream=True, timeout=60,
            agy_session_scope="scope")
        iterator = iter(stream)
        self.assertEqual(next(iterator).choices[0].delta.reasoning_content, "client-visible summary ")
        self.assertEqual(next(iterator).choices[0].delta.content, "Choosing ")
        self.assertIsNone(self.client._idle)
        sentinel.write_text("go", encoding="utf-8")
        chunks = list(iterator)
        final = next(chunk for chunk in chunks if chunk.choices and chunk.choices[0].finish_reason)
        self.assertEqual(final.choices[0].finish_reason, "tool_calls")
        self.assertIsNotNone(self.client._idle)
        self.assertFalse(self.client.is_closed)

    def test_streamed_preamble_matches_the_continuation_digest(self):
        log = Path(self.tmp) / "prompts.jsonl"
        sentinel = Path(self.tmp) / "release-stream"
        os.environ.update(FAKE_AGY_PROMPT_LOG=str(log), FAKE_AGY_STREAM_SENTINEL=str(sentinel))
        tools = [{"type": "function", "function": {"name": "clarify", "description": "Ask."}}]
        user = {"role": "user", "content": "STREAM_FORM"}
        kwargs = {"model": "gemini-4-neon", "tools": tools, "timeout": 60, "agy_session_scope": "scope"}
        stream = self.client.chat.completions.create(messages=[user], stream=True, **kwargs)
        iterator = iter(stream)
        first, second = next(iterator), next(iterator)
        self.assertEqual(second.choices[0].delta.content, "Choosing ")
        sentinel.write_text("go", encoding="utf-8")
        chunks = [first, second, *list(iterator)]
        self.assertIsNotNone(self.client._idle)
        visible = "".join((chunk.choices[0].delta.content or "") for chunk in chunks if chunk.choices)
        self.assertEqual(visible, "Choosing ")
        final = next(chunk for chunk in chunks if chunk.choices and chunk.choices[0].finish_reason)
        call = final.choices[0].delta.tool_calls[0]
        assistant_call = {"id": call.id, "type": "function",
                          "function": {"name": call.function.name, "arguments": call.function.arguments}}
        assistant = {"role": "assistant", "content": visible.strip(), "tool_calls": [assistant_call]}
        tool = {"role": "tool", "tool_call_id": call.id, "content": "preamble-result"}

        completion = self.client.chat.completions.create(messages=[user, assistant, tool], **kwargs)
        self.assertTrue(completion.choices[0].message.content.startswith("STATE "))
        prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(prompts), 2)
        self.assertNotIn("STREAM_FORM", prompts[1])
        self.assertNotIn("Available tools (OpenAI function schema)", prompts[1])
        self.assertIn("preamble-result", prompts[1])

    def test_interrupted_stream_never_parks_a_channel(self):
        sentinel = Path(self.tmp) / "release-stream"
        os.environ["FAKE_AGY_STREAM_SENTINEL"] = str(sentinel)
        stream = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "STREAM_FORM"}],
            tools=[{"type": "function", "function": {"name": "clarify"}}], stream=True, timeout=60,
            agy_session_scope="scope")
        iterator = iter(stream)
        self.assertEqual(next(iterator).choices[0].delta.reasoning_content, "client-visible summary ")
        self.assertEqual(next(iterator).choices[0].delta.content, "Choosing ")
        helper = int(Path(self.pidfile).read_text())
        stream.close()
        self.assertIsNone(self.client._idle)
        self.assertTrue(_wait_dead(helper), f"helper {helper} survived an interrupted stream")

    def test_hung_reused_round_uses_a_fresh_per_round_timeout(self):
        kwargs = {"model": "gemini-4-neon", "tools": self._tools(), "agy_session_scope": "scope"}
        user = {"role": "user", "content": "CALL_TOOL"}
        first = self.client.chat.completions.create(messages=[user], timeout=60, **kwargs)
        assistant = self._assistant_row(first)
        call_id = first.choices[0].message.tool_calls[0].id
        tool = {"role": "tool", "tool_call_id": call_id, "content": "HANG_ROUND"}
        helper = int(Path(self.pidfile).read_text())
        started = time.monotonic()
        with self.assertRaises(TimeoutError):
            self.client.chat.completions.create(messages=[user, assistant, tool], timeout=0.5, **kwargs)
        self.assertLess(time.monotonic() - started, 5)
        self.assertIsNone(self.client._idle)
        self.assertTrue(_wait_dead(helper), f"helper {helper} survived the round timeout")

    def test_multipart_first_round_continues_in_the_same_session(self):
        log = Path(self.tmp) / "prompts.jsonl"
        os.environ.update(FAKE_AGY_MAX_BYTES="4000", FAKE_AGY_PROMPT_LOG=str(log),
                          HERMES_AGY_ACP_MAX_PROMPT_BYTES="3000")
        body = "start\n" + ("filler line\n" * 300) + "\nCALL_TOOL"
        kwargs = {"model": "gemini-4-neon", "tools": self._tools(), "timeout": 60,
                  "agy_session_scope": "scope"}
        user = {"role": "user", "content": body}
        first = self.client.chat.completions.create(messages=[user], **kwargs)
        self.assertTrue(first.choices[0].message.tool_calls)
        first_lines = log.read_text(encoding="utf-8").splitlines()
        self.assertGreater(len(first_lines), 1)
        assistant = self._assistant_row(first)
        call_id = first.choices[0].message.tool_calls[0].id
        tool = {"role": "tool", "tool_call_id": call_id, "content": "tail-result"}
        second = self.client.chat.completions.create(messages=[user, assistant, tool], **kwargs)
        self.assertTrue(second.choices[0].message.content.startswith("STATE "))
        lines = log.read_text(encoding="utf-8").splitlines()
        continued = [json.loads(line) for line in lines[len(first_lines):]]
        self.assertEqual(len(continued), 1)
        self.assertIn("tail-result", continued[0])
        self.assertNotIn("filler line", continued[0])
        self.assertNotIn("Available tools (OpenAI function schema)", continued[0])

    def test_unapplied_model_setup_does_not_park_a_channel(self):
        completion = self.client.chat.completions.create(
            model="no-such-model", messages=[{"role": "user", "content": "CALL_TOOL"}],
            tools=self._tools(), timeout=60, agy_session_scope="scope")
        self.assertTrue(completion.choices[0].message.tool_calls)
        self.assertIsNone(self.client._idle)

    def test_model_without_thought_levels_still_reuses_the_session(self):
        # The Orchestrator models offer no thought_level, while Hermes still asks for an effort:
        # that must not count as a failed setup, or tool loops on those models never reuse.
        os.environ["FAKE_AGY_NO_LEVELS_AFTER_MODEL"] = "1"
        log = Path(self.tmp) / "prompts.jsonl"
        os.environ["FAKE_AGY_PROMPT_LOG"] = str(log)
        user = {"role": "user", "content": "CALL_TOOL"}
        kwargs = {"model": "gemini-4-carbon", "reasoning_effort": "high", "tools": self._tools(),
                  "timeout": 60, "agy_session_scope": "scope"}
        first = self.client.chat.completions.create(messages=[user], **kwargs)
        self.assertIsNotNone(self.client._idle)
        tool = {"role": "tool", "tool_call_id": first.choices[0].message.tool_calls[0].id, "content": "result"}
        self.client.chat.completions.create(messages=[user, self._assistant_row(first), tool], **kwargs)
        prompts = [json.loads(line) for line in log.read_text(encoding="utf-8").splitlines()]
        self.assertEqual(len(prompts), 2)
        self.assertIn("Continue the same Hermes request using only these new tool results", prompts[1])

    def test_fixed_budget_model_ignores_effort_without_a_warning(self):
        os.environ["FAKE_AGY_NO_LEVELS_AFTER_MODEL"] = "1"
        with self.assertNoLogs(m.logger, level="WARNING"):
            self.client.chat.completions.create(
                model="gemini-4-carbon", reasoning_effort="high",
                messages=[{"role": "user", "content": "hi"}], timeout=60)

    def test_model_selection_refreshes_effort_vocabulary_before_setting_it(self):
        os.environ["FAKE_AGY_NO_HIGH_AFTER_MODEL"] = "1"
        with self.assertLogs(m.logger, level="WARNING") as logs:  # a level the model lacks still warns
            completion = self.client.chat.completions.create(
                model="gemini-4-carbon", reasoning_effort="high",
                messages=[{"role": "user", "content": "hi"}], timeout=60)
        self.assertTrue(any("does not offer thought_level 'high'" in line for line in logs.output))
        state = self._state(completion)
        self.assertEqual((state["model"], state["thought_level"]), ("gemini-4-carbon", "medium"))
        self.assertEqual(state["failed_thought_level"], 0)

    @staticmethod
    def _capture(fn):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            return exc
        return None


class AccountUsageAndStreamingDecision(unittest.TestCase):
    @staticmethod
    def usage_payload():
        reset = (datetime.now(timezone.utc) + timedelta(days=2)).replace(microsecond=0)
        return {"status": "SUCCESS", "command": {"name": "usage", "data": {"groups": [
            {"name": "Gemini Models", "buckets": [
                {"window": "5h", "remaining_fraction": 0, "reset_time": "not-a-date"},
                {"window": "weekly", "remaining_fraction": 0.75,
                 "reset_time": reset.isoformat().replace("+00:00", "Z")},
                {"window": "monthly", "remaining_fraction": 0.5}]},
            {"name": "\x1b[31mClaude and GPT models\x1b[0m", "buckets": [
                {"window": "5h", "remaining_fraction": 0.25},
                {"window": "weekly", "remaining_fraction": 1}]},
            {"name": "bad", "buckets": [{"window": "weekly", "remaining_fraction": True},
                                        {"window": "5h", "remaining_fraction": 1.2},
                                        {"window": "weekly", "remaining_fraction": 10 ** 400},
                                        {"window": "weekly", "remaining_fraction": "0.5"}]},
            {"name": 42, "buckets": [{"window": "weekly", "remaining_fraction": 0.5}]},
            "not-a-group"]}}}

    def test_usage_snapshot_feeds_usage_and_status_lines(self):
        profile_module()
        from agent.account_usage import account_limit_lines
        from hermes_cli.status_report import account_usage_status_lines

        payload = self.usage_payload()
        run_result = SimpleNamespace(stdout=json.dumps(payload))
        with mock.patch.object(m.shutil, "which", return_value="/synthetic/agy.cmd"), \
                mock.patch.object(m.subprocess, "run", return_value=run_result):
            snapshot = m.fetch_agy_usage("agy-cli")
        self.assertEqual([w.label for w in snapshot.windows], [
            "Gemini Models - Weekly", "Gemini Models - 5h",
            "Claude and GPT models - Weekly", "Claude and GPT models - 5h"])
        self.assertEqual([w.scope for w in snapshot.windows], ["model"] * 4)
        self.assertEqual([w.used_percent for w in snapshot.windows], [25.0, 100.0, 0.0, 75.0])
        self.assertEqual(snapshot.windows[0].reset_at, datetime.fromisoformat(
            payload["command"]["data"]["groups"][0]["buckets"][1]["reset_time"]))
        self.assertIsNone(snapshot.windows[1].reset_at)
        with mock.patch.object(m.shutil, "which", return_value="/synthetic/agy.cmd"), \
                mock.patch.object(m.subprocess, "run", return_value=run_result) as run:
            usage_lines = account_limit_lines("agy-cli")
            status_lines = account_usage_status_lines("agy-cli")
        self.assertGreaterEqual(run.call_count, 2)
        command = run.call_args.args[0]
        self.assertEqual(command, ["/synthetic/agy.cmd", "usage", "--json"])
        self.assertIn("Antigravity - Gemini weekly limit: 25.0% used (75.0% remaining)", usage_lines)
        self.assertIn("[#####---------------]", usage_lines)
        self.assertTrue(any(line.startswith("Resets ") for line in usage_lines))
        self.assertNotIn("Claude", "\n".join(usage_lines))
        self.assertEqual(status_lines[0], "")
        self.assertEqual(status_lines[1:3], usage_lines[:2])

    def picker_usage(self, payload):
        profile = profile_module().agy_cli
        from hermes_cli import inventory
        from hermes_cli.model_picker_usage import on_demand_usage_payload

        rows = [{"slug": profile.name, "authenticated": True}]
        with mock.patch("providers.list_providers", return_value=[profile]), \
                mock.patch("hermes_cli.auth.read_credential_pool", return_value={}), \
                mock.patch("hermes_cli.models._provider_has_credentials", return_value=True), \
                mock.patch.object(m.shutil, "which", return_value="/synthetic/agy"), \
                mock.patch.object(m.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(payload))) as run:
            inventory._apply_usage(rows)
            run.assert_not_called()
            self.assertTrue(rows[0]["usage"]["on_demand"])
            self.assertEqual(rows[0]["usage"]["display_mode"], "persistent")
            row, = on_demand_usage_payload()["providers"]
            run.assert_called_once()
        self.assertEqual(row["slug"], profile.name)
        return row["usage"]

    def test_desktop_picker_uses_gemini_weekly_even_when_other_limits_are_lower_or_first(self):
        payload = self.usage_payload()
        groups = payload["command"]["data"]["groups"]
        bucket = groups[0]["buckets"][1]
        bucket.update(id="gemini-weekly", remaining_fraction=0.263)
        groups[0], groups[1] = groups[1], groups[0]
        usage = self.picker_usage(payload)
        self.assertFalse(usage["unavailable"])
        self.assertEqual(usage["display_mode"], "persistent")
        self.assertEqual(usage["precision"], 1)
        self.assertEqual(usage["summary_label"], "Antigravity - Gemini weekly limit")
        self.assertEqual(usage["model_shares"], [])
        self.assertEqual(len(usage["windows"]), 4)
        self.assertEqual(usage["windows"][0], {
            "label": "Gemini Models - Weekly", "scope": "model", "used_percent": 73.7,
            "resets_at": datetime.fromisoformat(bucket["reset_time"]).isoformat()})

    def test_desktop_picker_never_substitutes_another_limit_for_gemini_weekly(self):
        for replacement in ({"id": "different-weekly"}, {"remaining_fraction": True}, {"window": "monthly"}):
            with self.subTest(replacement=replacement):
                payload = self.usage_payload()
                payload["command"]["data"]["groups"][0]["buckets"][1].update(replacement)
                usage = self.picker_usage(payload)
                self.assertTrue(usage["unavailable"])
                self.assertFalse(usage.get("windows"))

    def test_missing_gemini_weekly_keeps_other_windows_only_in_json(self):
        profile_module()
        from agent.account_usage import account_limit_lines, fetch_account_usage
        from hermes_cli.subcommands.usage import usage_snapshot_document

        payload = self.usage_payload()
        groups = payload["command"]["data"]["groups"]
        groups[0]["buckets"].pop(1)
        groups[1]["buckets"][1]["id"] = "gemini-weekly"  # Contradicts its Claude/GPT group.
        with mock.patch.object(m.shutil, "which", return_value="/synthetic/agy"), \
                mock.patch.object(m.subprocess, "run", return_value=SimpleNamespace(stdout=json.dumps(payload))):
            document = usage_snapshot_document(fetch_account_usage("agy-cli"))
            self.assertEqual(account_limit_lines("agy-cli"), ["Usage temporarily unavailable"])
        self.assertEqual(document["title"], "Antigravity")
        self.assertTrue(document["unavailable_reason"])
        self.assertEqual([w["label"] for w in document["windows"]], [
            "Gemini Models - 5h", "Claude and GPT models - Weekly", "Claude and GPT models - 5h"])

    def test_usage_fetch_fails_open_without_a_snapshot(self):
        bad_json = SimpleNamespace(stdout="not json")
        cases = [
            mock.Mock(side_effect=FileNotFoundError("missing")),
            mock.Mock(side_effect=m.subprocess.TimeoutExpired(["agy"], 6)),
            mock.Mock(side_effect=m.subprocess.CalledProcessError(2, ["agy"])),
            mock.Mock(return_value=bad_json),
            mock.Mock(return_value=SimpleNamespace(stdout=json.dumps({"status": "ERROR"}))),
        ]
        for run_mock in cases:
            with mock.patch.object(m.shutil, "which", return_value="/synthetic/agy.cmd"), \
                    mock.patch.object(m.subprocess, "run", run_mock):
                self.assertIsNone(m.fetch_agy_usage("agy-cli"))
        with mock.patch.object(m.shutil, "which", return_value=None), \
                mock.patch.object(m.subprocess, "run") as not_launched:
            self.assertIsNone(m.fetch_agy_usage("agy-cli"))
        not_launched.assert_not_called()

    def test_profile_declares_no_efforts_for_fixed_budget_orchestrator_models(self):
        profile = profile_module().agy_cli
        for model in ("gemini-pro-orchestrator", "gemini-pro-orchestrator-neon"):
            self.assertEqual(profile.supported_reasoning_efforts(model), ())
        for model in ("gemini-4-neon", "claude-opus-5-5", None):
            self.assertEqual(profile.supported_reasoning_efforts(model), m.AGY_EFFORTS)

    def test_picker_and_setup_hide_effort_for_fixed_budget_models(self):
        profile = profile_module().agy_cli
        from agent.models_dev import get_model_capabilities
        from hermes_cli.inventory import _apply_capabilities
        from hermes_cli.main_provider_setup import _main_model_reasoning_efforts

        rows = [{"slug": profile.name, "models": ["gemini-pro-orchestrator-neon", "gemini-4-neon"]}]
        with mock.patch("providers.get_provider_profile", return_value=profile):
            for model in ("gemini-pro-orchestrator", "gemini-pro-orchestrator-neon"):
                self.assertIs(get_model_capabilities(profile.name, model, config={}).supports_reasoning, False)
                self.assertIsNone(_main_model_reasoning_efforts(model, profile.name))
            self.assertTrue(_main_model_reasoning_efforts("gemini-4-neon", profile.name))
            _apply_capabilities(rows, metadata_config={})
        self.assertFalse(rows[0]["capabilities"]["gemini-pro-orchestrator-neon"]["reasoning"])
        self.assertTrue(rows[0]["capabilities"]["gemini-4-neon"]["reasoning"])

    def test_profile_hook_hashes_the_scoped_conversation_without_leaking_ids(self):
        module = profile_module()
        home = self.enterContext(tempfile.TemporaryDirectory())
        session_id = "physical-conversation-id"
        with mock.patch("hermes_constants.get_hermes_home", return_value=home):
            extra, top_level = module.agy_cli.build_api_kwargs_extras(
                reasoning_config={"effort": "high"}, session_id=session_id)
        self.assertEqual(extra, {})
        self.assertEqual(top_level["reasoning_effort"], "high")
        self.assertEqual(top_level["agy_session_scope"],
                         hashlib.sha256(f"{home}\0{session_id}".encode()).hexdigest())
        self.assertNotIn(session_id, json.dumps(top_level))
        self.assertNotIn(home, json.dumps(top_level))
        with mock.patch("hermes_constants.get_hermes_home", return_value=home):
            _, other = module.agy_cli.build_api_kwargs_extras(session_id="other-conversation")
        self.assertNotEqual(other["agy_session_scope"], top_level["agy_session_scope"])

    def test_real_agent_perform_api_call_streams_before_completion_with_fake_acp(self):
        module = profile_module()
        home = self.enterContext(tempfile.TemporaryDirectory())
        runtime = self.enterContext(tempfile.TemporaryDirectory())
        state_dir = self.enterContext(tempfile.TemporaryDirectory())
        sentinel = Path(runtime) / "release-host-stream"
        clean = dict(os.environ)
        for key in list(clean):
            if re.search(r"(?i)(api[_-]?key|token|secret|password|passwd|credential)", key):
                clean.pop(key, None)
        clean.update({
            "HERMES_HOME": home,
            "HERMES_RUNTIME_DIR": runtime,
            "HERMES_INSTALL_STATE_DIR": state_dir,
            "HERMES_DISABLE_LAZY_INSTALLS": "1",
            "HERMES_AGY_ACP_COMMAND": sys.executable,
            "HERMES_AGY_ACP_ARGS": shlex.join([FAKE]),
            "FAKE_AGY_STREAM_SENTINEL": str(sentinel),
        })
        with mock.patch.dict(os.environ, clean, clear=True), mock.patch('hermes_logging.setup_logging'):
            from run_agent import AIAgent
            from agent.turn_api_call import perform_api_call

            agent = AIAgent(provider="agy-cli", model="gemini-4-neon", api_key="fixture",
                            base_url=module.agy_cli.base_url, enabled_toolsets=[], quiet_mode=True,
                            skip_context_files=True, skip_memory=True, save_trajectories=False)
            self.assertIsInstance(agent.client, module.agy_acp_client.AgyACPClient)
            self.assertEqual(agent.client._acp_command, sys.executable)
            progress = []
            visible = []

            def release_when_ready(text):
                if text:
                    visible.append(text)
                if progress and "ready" in "".join(visible) and not sentinel.exists():
                    sentinel.write_text("go", encoding="utf-8")

            agent.reasoning_callback = progress.append
            agent.stream_delta_callback = release_when_ready
            kwargs = {"model": agent.model, "messages": [{"role": "user", "content": "STREAM_HANDSHAKE"}]}
            try:
                verdict = perform_api_call(
                    agent, api_kwargs=kwargs, _original_api_kwargs=kwargs, _llm_middleware_trace=[],
                    _moa_prepared_request=None, _retry=SimpleNamespace(), thinking_spinner=None,
                    retry_count=0, api_call_count=0, api_request_id="agy-fixture-request",
                    effective_task_id=None, turn_id="agy-fixture-turn", interrupted=False)
                self.assertEqual(verdict.action, "fallthrough")
                response = verdict.response
                self.assertEqual(progress, ["fixture reasoning"])
                self.assertEqual(response.choices[0].message.content,
                                 'visible <tag> 2 < 3 {"id":"item", "name":"ok"} ready\nanswer')
                self.assertEqual(response.choices[0].message.reasoning_content, "fixture reasoning")
                self.assertEqual(response.usage.total_tokens, 107)
                self.assertEqual(response.choices[0].finish_reason, "stop")
            finally:
                agent.close()

    def test_process_marker_opts_into_streaming_and_legacy_acp_does_not(self):
        module = profile_module()
        from agent.turn_api_call import _should_stream

        agent = SimpleNamespace(provider="agy-cli", base_url=module.agy_cli.base_url,
                                _disable_streaming=False, _has_stream_consumers=lambda: True)
        self.assertEqual(module.agy_cli.base_url, "process://agy-cli")
        self.assertTrue(module.agy_cli.supports_streaming)
        self.assertEqual(module.agy_cli.create_client().base_url, "process://agy-cli")
        self.assertTrue(_should_stream(agent))
        agent.base_url = "acp://agy"
        self.assertFalse(_should_stream(agent))



if __name__ == "__main__":
    unittest.main()
