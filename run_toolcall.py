#!/usr/bin/env python3
"""Exact tool-call bench: 8 tasks, 6 distractor tools, exact scoring.

Model: scaledown/toolcall-fast:free via OpenRouter (free pool).
One call per task, temperature 0, no retries. A task passes only if
the model calls the exact expected tool with every expected argument
exactly right (types included), or, for the no-tool task, calls
nothing. On a 429 the run stops immediately and records the cut.
"""
import json, os, sys, time

sys.path.insert(0, os.path.expanduser(
    "~/workspace/custom-connectors/custom.openrouter/bin"))
from openrouter import request

MODEL = "scaledown/toolcall-fast:free"

def tool(name, desc, props, required):
    return {"type": "function", "function": {
        "name": name, "description": desc,
        "parameters": {"type": "object", "properties": props,
                       "required": required}}}

TOOLS = [
    tool("get_weather", "Current weather for a city",
         {"city": {"type": "string"},
          "units": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
         ["city", "units"]),
    tool("calculate", "Evaluate an arithmetic expression",
         {"expression": {"type": "string"}}, ["expression"]),
    tool("search_files", "Search file contents for a pattern",
         {"pattern": {"type": "string"}, "path": {"type": "string"}},
         ["pattern", "path"]),
    tool("read_file", "Read a file from the workspace",
         {"path": {"type": "string"},
          "line_start": {"type": "integer"}}, ["path"]),
    tool("create_calendar_event", "Create a calendar event",
         {"title": {"type": "string"}, "date": {"type": "string"},
          "time": {"type": "string"},
          "duration_minutes": {"type": "integer"}},
         ["title", "date", "time", "duration_minutes"]),
    tool("send_email", "Send an email",
         {"to": {"type": "string"}, "subject": {"type": "string"},
          "body": {"type": "string"}}, ["to", "subject", "body"]),
    tool("convert_currency", "Convert an amount between currencies",
         {"amount": {"type": "number"}, "from_currency": {"type": "string"},
          "to_currency": {"type": "string"}},
         ["amount", "from_currency", "to_currency"]),
]

TASKS = [
    ("weather", "What is the weather in Austin right now? Use fahrenheit.",
     "get_weather", {"city": "Austin", "units": "fahrenheit"}),
    ("calc", "Use the calculator to evaluate (17*24)+9.",
     "calculate", {"expression": "(17*24)+9"}),
    ("search", "Search for the pattern TODO under the src/ directory.",
     "search_files", {"pattern": "TODO", "path": "src/"}),
    ("read", "Read the file config/settings.yaml starting at line 40.",
     "read_file", {"path": "config/settings.yaml", "line_start": 40}),
    ("event", "Create a calendar event titled Deploy review on 2026-12-22 "
              "at 15:00 lasting 30 minutes.",
     "create_calendar_event",
     {"title": "Deploy review", "date": "2026-12-22", "time": "15:00",
      "duration_minutes": 30}),
    ("email", "Send an email to ops@example.com with subject Build failed "
              "and body The nightly build failed at step 3.",
     "send_email", {"to": "ops@example.com", "subject": "Build failed",
                    "body": "The nightly build failed at step 3."}),
    ("fx", "Convert 250 USD to EUR.",
     "convert_currency",
     {"amount": 250, "from_currency": "USD", "to_currency": "EUR"}),
    ("no_tool", "What is 2+2? Answer directly. Do not call any tool.",
     None, {}),
]

def main():
    rows, calls = [], 0
    for name, prompt, want_tool, want_args in TASKS:
        payload = {"model": MODEL, "temperature": 0, "max_tokens": 600,
                   "tools": TOOLS,
                   "messages": [{"role": "user", "content": prompt}]}
        t0 = time.perf_counter()
        status, body = request("POST", "/chat/completions", payload)
        wall = round(time.perf_counter() - t0, 3)
        calls += 1
        if status != 200:
            rows.append({"task": name, "status": status,
                         "error": str(body)[:300], "wall_s": wall})
            print(f"{name}: HTTP {status}, stopping")
            break
        msg = body["choices"][0]["message"]
        tcs = msg.get("tool_calls") or []
        got_tool, got_args = None, {}
        if tcs:
            got_tool = tcs[0]["function"]["name"]
            try:
                got_args = json.loads(tcs[0]["function"]["arguments"])
            except Exception:
                got_args = {"_unparseable": tcs[0]["function"]["arguments"]}
        usage = body.get("usage") or {}
        passed = (got_tool == want_tool and len(tcs) == (0 if want_tool is None else 1)
                  and all(got_args.get(k) == v and type(got_args.get(k)) is type(v)
                          or (isinstance(v, (int, float)) and got_args.get(k) == v)
                          for k, v in want_args.items()))
        rows.append({"task": name, "status": status, "wall_s": wall,
                     "want_tool": want_tool, "got_tool": got_tool,
                     "want_args": want_args, "got_args": got_args,
                     "n_tool_calls": len(tcs), "passed": bool(passed),
                     "prompt_tokens": usage.get("prompt_tokens"),
                     "completion_tokens": usage.get("completion_tokens"),
                     "content": (msg.get("content") or "")[:200]})
        print(f"{name}: {got_tool} {got_args} passed={passed} {wall}s")
    result = {"model": MODEL, "model_calls": calls, "tasks": rows,
              "passed": sum(1 for r in rows if r.get("passed")),
              "attempted": len(rows)}
    path = os.path.join(os.path.dirname(os.path.abspath(__file__)), "results.json")
    json.dump(result, open(path, "w"), indent=2)
    print(json.dumps({k: result[k] for k in
                      ("model", "model_calls", "passed", "attempted")}, indent=2))

if __name__ == "__main__":
    main()
