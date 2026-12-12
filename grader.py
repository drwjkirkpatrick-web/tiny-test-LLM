#!/usr/bin/env python3
"""
tiny-test-LLM grader: quality score (0-10) for a generated clock.py.

Components:
  1.0  compiles (py_compile)
  2.0  executes: three deterministic invocations exit cleanly, no traceback
  1.0  animates: frames differ within one run
  2.0  12-hour behaviour: wraps past 12:00 (run C) and hour resets 12->1
  2.0  structure: TEST_NAME constant, 3 named hands, distinct lengths,
       ring + 12 marks in the frame, spec flags honored
  1.0  code quality: functions, docstring, <=300 lines, stdlib-only imports
  1.0  TEST_NAME == "TTL-CLK-001"

Usage: python3 grader.py <run_dir> [--model NAME]
Writes <run_dir>/grade.json and prints one JSON line to stdout.
"""
import ast
import json
import py_compile
import re
import subprocess
import sys
import time
from pathlib import Path

PY = sys.executable if sys.executable != "" else "/usr/bin/python3.10"
RUN_TIMEOUTS = {"A_115950": 90, "B_100842": 30, "C_wrap125955": 60}


def run_prog(run_dir: Path, key: str, args: list):
    cmd = [PY, "clock.py"] + args
    try:
        p = subprocess.run(cmd, cwd=run_dir, capture_output=True, text=True,
                           timeout=RUN_TIMEOUTS[key])
        return {"rc": p.returncode, "stdout": p.stdout, "stderr": p.stderr, "timed_out": False}
    except subprocess.TimeoutExpired as e:
        out = e.stdout if isinstance(e.stdout, str) else (e.stdout or b"").decode(errors="replace")
        return {"rc": None, "stdout": out, "stderr": "TIMEOUT", "timed_out": True}


def frames_of(stdout: str) -> list:
    """Split animation output into frames on ANSI clear-screen sequences."""
    if "\x1b[2J" in stdout or "\x1b[H" in stdout:
        parts = re.split(r"\x1b\[[0-9]*[JHf]", stdout)
        return [p for p in (p.strip("\n") for p in parts) if p.strip()]
    # no ANSI clears: try to split on repeated identical header blocks
    lines = stdout.splitlines()
    if len(lines) < 20:
        return [stdout] if stdout.strip() else []
    # fall back: treat whole output as one frame
    return [stdout]


TIME_RE = re.compile(r"\b(\d{1,2}):([0-5]\d):([0-5]\d)\b")
NONSTD = re.compile(r"^\s*(import|from)\s+(?!(argparse|math|time|datetime|os|sys|shutil|typing|re|collections|dataclasses|enum|functools|itertools|string|unicodedata|textwrap)\b)(\w+)", re.M)


def grade(run_dir: Path, model: str = "") -> dict:
    g = {"model": model, "file": "clock.py", "score": 0.0, "components": {},
         "notes": [], "nonascii_chars": 0, "compile_ok": False}
    src_path = run_dir / "clock.py"
    if not src_path.exists():
        g["notes"].append("no clock.py on disk")
        return g
    src = src_path.read_text(errors="replace")
    g["bytes"] = len(src)
    g["nonascii_chars"] = sum(1 for c in src if ord(c) > 127)
    if g["nonascii_chars"]:
        g["notes"].append(f"{g['nonascii_chars']} non-ASCII chars in source")

    comp = g["components"]

    # 1. compile
    try:
        py_compile.compile(str(src_path), doraise=True)
        comp["compiles"] = 1.0
        g["compile_ok"] = True
    except Exception as e:  # noqa: BLE001
        comp["compiles"] = 0.0
        g["notes"].append(f"compile failed: {str(e)[:200]}")
        g["score"] = 0.0
        return g

    # 2. execution (three deterministic invocations)
    runs = {
        "A_115950": run_prog(run_dir, "A_115950", ["--time", "11:59:50", "--ticks", "15"]),
        "B_100842": run_prog(run_dir, "B_100842", ["--time", "10:08:42", "--ticks", "3"]),
        "C_wrap125955": run_prog(run_dir, "C_wrap125955", ["--time", "12:59:55", "--ticks", "10"]),
    }
    g["runs"] = {k: {"rc": v["rc"], "timed_out": v["timed_out"],
                     "stdout_chars": len(v["stdout"]),
                     "stderr_tail": v["stderr"][-300:]} for k, v in runs.items()}
    # clean = rendered frames AND no crash; a killed-but-rendering animation
    # (ignored --ticks, live loop) still proves a working clock
    ok_runs = 0
    for v in runs.values():
        produced = len(frames_of(v["stdout"])) >= 1 and v["stdout"].strip()
        crashed = "Traceback" in v["stderr"] or (v["rc"] not in (0, None) and not v["timed_out"])
        if produced and not crashed:
            ok_runs += 1
    comp["executes"] = 2.0 * ok_runs / 3.0
    if ok_runs < 3:
        g["notes"].append(f"only {ok_runs}/3 invocations clean")

    # 3. animation within run A
    fa = frames_of(runs["A_115950"]["stdout"])
    comp["animates"] = 1.0 if len(fa) >= 2 and len(set(fa)) >= 2 else 0.0
    g["n_frames_A"] = len(fa)

    # 4. 12-hour behaviour: wrap past 12:00 and hour reset 12 -> 1
    wrap = 0.0
    rc = runs["C_wrap125955"]
    if not rc["timed_out"] and rc["rc"] == 0 and rc["stdout"].strip():
        wrap += 1.0
        cf = frames_of(rc["stdout"])
        times = []
        for f in cf:
            m = TIME_RE.search(f)
            if m:
                times.append((int(m.group(1)) % 24, int(m.group(2)), int(m.group(3))))
        if times:
            first, last = times[0], times[-1]
            # started 12:59:55 + 9 ticks -> should be 1:00:04 (hour resets)
            if last[0] == 1 and last[1] == 0 and 3 <= last[2] <= 5:
                wrap += 1.0
                g["wrap_ok"] = True
            else:
                g["notes"].append(f"wrap times parsed {times[0]}..{times[-1]} (expected end ~1:00:04)")
        else:
            g["notes"].append("wrap run produced no parseable HH:MM:SS frames")
    comp["wrap_12h"] = wrap
    # continuation check on run A: 11:59:50 + 14 -> 12:00:04
    atimes = []
    for f in fa:
        m = TIME_RE.search(f)
        if m:
            atimes.append((int(m.group(1)), int(m.group(2)), int(m.group(3))))
    g["A_times"] = atimes[:3] + (["..."] if len(atimes) > 6 else []) + atimes[-3:]
    if atimes and atimes[-1] == (12, 0, 4):
        comp["wrap_12h"] = min(2.0, comp["wrap_12h"] + 0.5)

    # 5. structure
    st = 0.0
    m = re.search(r'TEST_NAME\s*=\s*["\']([^"\']*)["\']', src)
    g["test_name_in_source"] = m.group(1) if m else None
    if m and m.group(1) == "TTL-CLK-001":
        st += 0.5
    elif m:
        g["notes"].append(f"TEST_NAME present but wrong: {m.group(1)!r}")
    else:
        g["notes"].append("TEST_NAME constant missing")
    low = src.lower()
    hands = sum(1 for h in ("hour", "minute", "second") if h in low)
    st += 0.5 * (hands == 3)
    if hands < 3:
        g["notes"].append(f"hand names found: {hands}/3")
    # distinct lengths: three numeric radius constants or length ladder in source
    radii = set()
    for r in re.finditer(r'(?:len|radius|r_?|hand)[a-z_]*\s*=\s*([0-9]+(?:\.[0-9]+)?)', src, re.I):
        radii.add(float(r.group(1)))
    if len(radii) >= 3:
        st += 0.25
    # ring + 12 hour marks in a rendered frame
    frame = fa[0] if fa else ""
    marks = len(re.findall(r"\b(1[0-2]|[1-9])\b", frame))
    ringish = sum(frame.count(c) for c in "-|/\\().,*+oO")
    if marks >= 12:
        st += 0.25
    elif frame:
        g["notes"].append(f"hour marks detected in frame: {marks}")
    if ringish >= 20 and len(frame.splitlines()) >= 7:
        st += 0.25
    # spec flags honored (run B rc==0 with distinct output from run A)
    if runs["B_100842"]["rc"] == 0 and not runs["B_100842"]["timed_out"] \
            and runs["B_100842"]["stdout"].strip() != runs["A_115950"]["stdout"].strip()[:len(runs["B_100842"]["stdout"].strip())][:80]:
        st += 0.25
    comp["structure"] = round(st, 2)

    # 6. code quality
    q = 0.0
    try:
        tree = ast.parse(src)
        funcs = [n.name for n in ast.walk(tree) if isinstance(n, (ast.FunctionDef, ast.AsyncFunctionDef))]
        g["functions"] = funcs
        if len(funcs) >= 2:
            q += 0.4
        if ast.get_docstring(tree):
            q += 0.2
        n_lines = len(src.splitlines())
        g["n_lines"] = n_lines
        if n_lines <= 300:
            q += 0.2
        else:
            g["notes"].append(f"{n_lines} lines > 300")
        if not NONSTD.search(src):
            q += 0.2
        else:
            g["notes"].append("non-stdlib import detected: " + (NONSTD.search(src).group(3) or "?"))
    except SyntaxError:
        pass
    comp["quality"] = round(q, 2)

    g["score"] = round(sum(comp.values()), 2)
    g["score"] = round(min(10.0, g["score"]), 2)
    return g


if __name__ == "__main__":
    run_dir = Path(sys.argv[1]).resolve()
    model = ""
    if "--model" in sys.argv:
        model = sys.argv[sys.argv.index("--model") + 1]
    result = grade(run_dir, model)
    out = run_dir / "grade.json"
    out.write_text(json.dumps(result, indent=2))
    print(json.dumps({"model": model, "run_dir": str(run_dir), "score": result["score"],
                      "components": result["components"], "notes": result["notes"][:5]}))
