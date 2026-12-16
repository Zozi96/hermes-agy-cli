"""Behavioral tests for the agy-cli client against a scripted ACP agent (tests/fake_agy.py).

Needs Hermes' source on the import path (for ``agent.acp_client``). Point HERMES_AGENT_SRC at a
hermes-agent checkout or install dir when it is not importable already:

    HERMES_AGENT_SRC=/path/to/hermes-agent python -m unittest discover -s tests -v
"""

from __future__ import annotations

import json
import os
import sys
import tempfile
import threading
import time
import unittest
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
FAKE = str(ROOT / "tests" / "fake_agy.py")
if src := os.environ.get("HERMES_AGENT_SRC"):
    sys.path.insert(0, src)
sys.path.insert(0, str(ROOT))

try:
    import agy_acp_client as m
except ImportError as exc:  # pragma: no cover - environment guard
    raise unittest.SkipTest(f"Hermes source not importable ({exc}); set HERMES_AGENT_SRC") from exc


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
            "outputTokens": 31, "thoughtTokens": 12, "totalTokens": 351,
        })
        # Missing final usage falls back to the last part that reported inputTokens.
        fallback = m._merge_part_usage([parts[0], parts[1], None, {"outputTokens": 5}])
        self.assertEqual(fallback["inputTokens"], 210)
        self.assertEqual(fallback["cachedReadTokens"], 100)
        self.assertEqual(fallback["outputTokens"], 21)
        self.assertEqual(fallback["totalTokens"], 231)
        # Bools and non-finite numbers are ignored; empty input returns {}.
        self.assertEqual(m._merge_part_usage([None, "bad"]), {})
        self.assertEqual(m._merge_part_usage([{"inputTokens": True, "outputTokens": float("inf")}]), {})


class AgainstFakeAgent(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.mkdtemp()
        self.pidfile = os.path.join(self.tmp, "helper.pid")
        self._env = {k: os.environ.get(k) for k in ("OPENAI_API_KEY", "FAKE_AGY_CHILD_PIDFILE", "FAKE_AGY_HANG",
                                                 "FAKE_AGY_MAX_BYTES", "FAKE_AGY_PROMPT_LOG",
                                                 "HERMES_AGY_ACP_MAX_PROMPT_BYTES")}
        os.environ["OPENAI_API_KEY"] = "sk-test-not-real"
        os.environ["FAKE_AGY_CHILD_PIDFILE"] = self.pidfile
        os.environ.pop("FAKE_AGY_HANG", None)
        self.client = m.AgyACPClient(command=sys.executable, args=[FAKE], acp_cwd=self.tmp)

    def tearDown(self):
        self.client.close()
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

    def test_tool_call_bridge(self):
        tools = [{"type": "function", "function": {"name": "skills_list", "description": "x",
                                                   "parameters": {"type": "object", "properties": {}}}}]
        completion = self.client.chat.completions.create(
            model="gemini-4-neon", messages=[{"role": "user", "content": "CALL_TOOL"}], tools=tools, timeout=60)
        choice = completion.choices[0]
        self.assertEqual(choice.finish_reason, "tool_calls")
        self.assertEqual(choice.message.tool_calls[0].function.name, "skills_list")
        self.assertEqual(json.loads(choice.message.tool_calls[0].function.arguments), {})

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
    def _capture(fn):
        try:
            fn()
        except BaseException as exc:  # noqa: BLE001 - the test inspects it
            return exc
        return None


if __name__ == "__main__":
    unittest.main()
