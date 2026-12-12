#!/usr/bin/env python3
"""
tiny-test-LLM sweep driver.

For each manifest model (resumable):
  1. create per-model run dir, register it as a Serena project
  2. launch llama-server via `systemd-run --user --scope` (escapes the
     Hermes-worker memcg; needs XDG_RUNTIME_DIR/DBUS in env), sized by
     manifest (ctx / KV mode / template), health-poll 503-aware
  3. run the Serena agent bridge (venv python, cwd=run_dir) under a
     wall-clock cap
  4. grade clock.py (grader.py), parse tok/s from the server log timings
  5. write results/<model>.json + append metrics.jsonl, print DONE line
  6. kill the server, wait for memory to settle before the next model

Usage:
  python3 run_sweep.py                      # all manifest models
  python3 run_sweep.py --models qwen2.5-coder-3b,gemma2-2b
  python3 run_sweep.py --limit 3
  python3 run_sweep.py --rerun --models gemma2-2b
  python3 run_sweep.py --leaderboard-only
"""
import argparse
import json
import os
import re
import shutil
import signal
import subprocess
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path

REPO = Path(__file__).resolve().parent
VENV_PY = Path.home() / ".venvs/serena-bridge/bin/python"
SERENA_BIN = Path.home() / ".local/bin/serena"
LLAMA_SERVER = Path.home() / "llama.cpp/build/bin/llama-server"
PORT = 8091
BASE_URL = f"http://127.0.0.1:{PORT}"
LOAD_TIMEOUT = 420          # s, server load + health
SETTLE_MIN_FREE_GB = 4.0    # wait until this much MemAvailable before next model
UID = os.getuid()

FULL_TOOLS = ["create_text_file", "read_file", "replace_content", "list_dir",
              "search_for_pattern", "get_symbols_overview", "find_symbol"]
LITE_TOOLS = ["create_text_file", "read_file"]


def log(msg: str):
    print(f"[{time.strftime('%H:%M:%S')}] {msg}", flush=True)


def mem_available_gb() -> float:
    with open("/proc/meminfo") as f:
        for line in f:
            if line.startswith("MemAvailable"):
                return int(line.split()[1]) / 1e6
    return 0.0


def clean_env(extra: dict = None) -> dict:
    """Minimal env — PYTHONPATH poison guard (Hermes kernel env must not leak)."""
    env = {
        "PATH": "/usr/local/bin:/usr/bin:/bin",
        "HOME": os.path.expanduser("~"),
        "USER": os.environ.get("USER", "walker"),
        "XDG_RUNTIME_DIR": f"/run/user/{UID}",
        "DBUS_SESSION_BUS_ADDRESS": f"unix:path=/run/user/{UID}/bus",
        "GGML_CUDA_NO_PINNED": "1",
        "GGML_CUDA_ENABLE_UNIFIED_MEMORY": "1",
    }
    if extra:
        env.update(extra)
    return env


def wait_settle(min_gb: float = SETTLE_MIN_FREE_GB, max_s: int = 120, min_s: int = 15):
    t0 = time.time()
    while time.time() - t0 < max_s:
        if time.time() - t0 >= min_s and mem_available_gb() >= min_gb:
            return True
        time.sleep(5)
    return mem_available_gb() >= min_gb


def kill_proc_group(proc: subprocess.Popen):
    try:
        os.killpg(proc.pid, signal.SIGTERM)
        proc.wait(timeout=15)
    except Exception:  # noqa: BLE001
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except Exception:  # noqa: BLE001
            pass


def launch_server(m: dict, run_dir: Path, kv_mode: str, log_path: Path) -> subprocess.Popen:
    unit = f"ttl-serve-{re.sub(r'[^a-zA-Z0-9]', '-', m['model'])[:40]}"
    cmd = ["systemd-run", "--user", "--scope", f"--unit={unit}", str(LLAMA_SERVER),
           "-m", m["file"], "--alias", m["model"],
           "--host", "127.0.0.1", "--port", str(PORT),
           "-ngl", "999", "-c", str(m["ctx"]), "-fa", "on",
           "-np", "1", "-t", "6", "-b", "512", "-ub", "512",
           "--jinja", "--no-webui"]
    # NOTE: no --chat-template. Validated 2026-12-11: explicit template names
    # (gemma/llama3/phi3/...) combined with --jinja render an EMPTY prompt in
    # llama-server v1.1.1 (prompt_n=3-4) — the model never sees the task.
    # Embedded GGUF templates render correctly for every arch tested.
    if kv_mode == "q4_0":
        cmd += ["-ctk", "q4_0", "-ctv", "q4_0"]
    logf = open(log_path, "w")
    return subprocess.Popen(cmd, env=clean_env(), stdout=logf,
                            stderr=subprocess.STDOUT, start_new_session=True)


def health_ok(timeout_s: int, proc: subprocess.Popen) -> bool:
    t0 = time.time()
    while time.time() - t0 < timeout_s:
        if proc.poll() is not None:
            return False  # died during load
        try:
            with urllib.request.urlopen(f"{BASE_URL}/health", timeout=3) as r:
                if r.status == 200:
                    return True
        except urllib.error.HTTPError as e:
            if e.code == 503:
                pass  # loading
        except Exception:  # noqa: BLE001
            pass
        time.sleep(3)
    return False


TIMINGS_RE = [
    # print_timings:        eval time =    1234.56 ms /   128.00 runs   (    9.64 ms per token,   103.68 tokens per second)
    (re.compile(r"prompt eval time =\s*[\d.]+\s*ms\s*/\s*([\d.]+)\s*tokens.*?,\s*([\d.,]+)\s*tokens per second"), "prompt"),
    (re.compile(r"(?<!prompt )eval time =\s*[\d.]+\s*ms\s*/\s*([\d.]+)\s*tokens.*?,\s*([\d.,]+)\s*tokens per second"), "gen"),
]


def parse_timings(server_log: Path) -> dict:
    prompt_tokens = prompt_seconds = gen_tokens = gen_seconds = 0.0
    if not server_log.exists():
        return {}
    text = server_log.read_text(errors="replace")
    for line in text.splitlines():
        for rx, kind in TIMINGS_RE:
            m = rx.search(line)
            if m:
                toks = float(m.group(1).replace(",", ""))
                tps = float(m.group(2).replace(",", "")) or 0.0
                if toks > 0 and tps > 0:
                    secs = toks / tps
                    if kind == "prompt":
                        prompt_tokens += toks
                        prompt_seconds += secs
                    else:
                        gen_tokens += toks
                        gen_seconds += secs
                break
    out = {}
    if prompt_tokens:
        out["tok_s_prompt"] = round(prompt_tokens / prompt_seconds, 2)
        out["prompt_tokens"] = int(prompt_tokens)
    if gen_tokens:
        out["tok_s_gen"] = round(gen_tokens / gen_seconds, 2)
        out["gen_tokens"] = int(gen_tokens)
    return out


def register_serena(run_dir: Path):
    try:
        subprocess.run([str(SERENA_BIN), "project", "create"], cwd=run_dir,
                       env={k: v for k, v in clean_env().items() if not k.startswith("GGML")},
                       capture_output=True, timeout=120)
        return True
    except Exception as e:  # noqa: BLE001
        log(f"  serena register failed: {e}")
        return False


def write_config(run_dir: Path, m: dict, manifest: dict, wall_s: int):
    tools = LITE_TOOLS if m.get("lite_tools") else FULL_TOOLS
    s = manifest["sampling"]
    cfg = {
        "llm": {
            "base_url": f"{BASE_URL}/v1", "model": m["model"],
            "max_tokens": m["max_tokens"], "temperature": s["temp"],
            "top_p": s["top_p"], "top_k": s["top_k"],
            "repeat_penalty": s["repeat_penalty"],
            "timeout": 1500.0, "context_window": m["ctx"],
        },
        "agent": {"max_turns": manifest["bridge"]["max_turns"],
                  "max_tool_result_chars": 8000, "wall_seconds": wall_s},
        "serena": {"bin": str(SERENA_BIN), "context": "", "project": str(run_dir),
                   "tools_allowlist": tools},
        "output": {"filename": "clock.py", "log_file": "agent_log.json"},
    }
    import yaml
    with open(run_dir / "agent_config.yaml", "w") as f:
        yaml.safe_dump(cfg, f, sort_keys=False)


def test_model(m: dict, manifest: dict, results_dir: Path, wall_s: int) -> dict:
    model = m["model"]
    run_dir = REPO / "runs" / model
    run_dir.mkdir(parents=True, exist_ok=True)
    for stale in ("clock.py", "agent_log.json", "bridge_result.json", "grade.json"):
        (run_dir / stale).unlink(missing_ok=True)
    shutil.copy(REPO / "prompt_clock.txt", run_dir / "prompt.txt")
    (run_dir / "system_prompt.txt").write_text((REPO / "system_prompt.txt").read_text())

    rec = {"model": model, "file": m["file"], "file_gb": m["file_gb"],
           "ctx": m["ctx"], "max_tokens": m["max_tokens"], "kv_mode": m["kv_mode"],
           "template": m.get("template", "-"), "lite_tools": m.get("lite_tools", False),
           "status": "ok", "timestamp": time.strftime("%Y-%m-%d %H:%M:%S")}

    register_serena(run_dir)
    write_config(run_dir, m, manifest, wall_s)

    kv_mode = m["kv_mode"]
    for attempt in (1, 2):
        log(f"  launching llama-server (attempt {attempt}, kv={kv_mode})")
        proc = launch_server(m, run_dir, kv_mode, run_dir / "server.log")
        ok = health_ok(LOAD_TIMEOUT, proc)
        if ok:
            break
        kill_proc_group(proc)
        time.sleep(5)
        tail = (run_dir / "server.log").read_text(errors="replace")[-400:] if (run_dir / "server.log").exists() else ""
        rec["load_log_tail"] = tail
        if attempt == 1 and kv_mode == "q4_0":
            kv_mode = "f16"  # q4_0 KV rejected -> retry f16
            continue
        rec["status"] = "load_failed"
        return finish(rec, run_dir, results_dir)

    # bridge run
    log("  running agent bridge")
    t0 = time.time()
    bridge_timeout = wall_s + 420  # serena startup + grader margin
    with open(run_dir / "bridge_stdout.log", "w") as bf:
        bproc = subprocess.Popen([str(VENV_PY), "-u", str(REPO / "agent_bridge.py"),
                                  str(run_dir / "prompt.txt")],
                                 cwd=run_dir, stdout=bf, stderr=subprocess.STDOUT,
                                 env=clean_env(), start_new_session=True)
        try:
            bproc.wait(timeout=bridge_timeout)
        except subprocess.TimeoutExpired:
            kill_proc_group(bproc)
            rec["bridge_killed"] = True
    rec["bridge_elapsed"] = round(time.time() - t0, 1)

    bres = {}
    if (run_dir / "bridge_result.json").exists():
        try:
            bres = json.loads((run_dir / "bridge_result.json").read_text())
        except Exception:  # noqa: BLE001
            pass
    rec["turns"] = bres.get("turns", 0)
    rec["tool_calls"] = bres.get("tool_calls", 0)
    rec["tools_supported"] = bres.get("tools_supported", True)
    rec["salvaged"] = bres.get("salvaged", False)
    rec["timed_out"] = bres.get("timed_out", False) or rec.get("bridge_killed", False)
    rec["completion_tokens"] = bres.get("completion_tokens", 0)
    # empty-prompt guard: explicit-template renders collapsed to ~3 tokens in
    # llama-server v1.1.1; flag it instead of silently scoring 0
    _pn = sum(t.get("prompt_n") or 0 for t in (bres.get("timings") or []))
    if _pn and _pn < 150:
        rec["status"] = "empty_prompt"
        rec["prompt_n_seen"] = _pn
    if rec["turns"] == 0 and rec["completion_tokens"] == 0 and not (run_dir / "clock.py").exists():
        rec["status"] = "bridge_error"

    # grade
    log("  grading")
    try:
        g = subprocess.run(["/usr/bin/python3.10", str(REPO / "grader.py"), str(run_dir),
                            "--model", model], capture_output=True, text=True, timeout=420)
        grade = json.loads(g.stdout.strip().splitlines()[-1]) if g.stdout.strip() else {}
    except Exception as e:  # noqa: BLE001
        grade = {"score": 0.0, "components": {}, "notes": [f"grader error: {e}"]}
    rec["score"] = grade.get("score", 0.0)
    rec["components"] = grade.get("components", {})
    rec["grade_notes"] = grade.get("notes", [])

    rec.update(parse_timings(run_dir / "server.log"))

    kill_proc_group(proc)
    time.sleep(3)
    return finish(rec, run_dir, results_dir)


def finish(rec: dict, run_dir: Path, results_dir: Path) -> dict:
    results_dir.mkdir(exist_ok=True)
    out = results_dir / f"{rec['model']}.json"
    out.write_text(json.dumps(rec, indent=2, default=str))
    with open(REPO / "metrics.jsonl", "a") as f:
        f.write(json.dumps(rec, default=str) + "\n")
    return rec


def leaderboard(results_dir: Path):
    rows = []
    for p in sorted(results_dir.glob("*.json")):
        try:
            rows.append(json.loads(p.read_text()))
        except Exception:  # noqa: BLE001
            pass
    rows.sort(key=lambda r: (-(r.get("score") or 0), -(r.get("tok_s_gen") or 0)))
    lines = ["# tiny-test-LLM — TTL-CLK-001 results", "",
             "Task: iterative Python ASCII 12-hour clock (hour/minute/second hands),",
             "Serena agent bridge available. Score /10 = grader.py. tok/s = server",
             "print_timings, completion tokens / gen wall time.", "",
             "| # | model | score | gen tok/s | prompt tok/s | gen tok | turns | tools | status |",
             "|---|-------|-------|-----------|--------------|---------|-------|-------|--------|"]
    for i, r in enumerate(rows, 1):
        lines.append(
            f"| {i} | {r['model']} | {r.get('score', 0):.1f} | "
            f"{r.get('tok_s_gen', '-')} | {r.get('tok_s_prompt', '-')} | "
            f"{r.get('gen_tokens', '-')} | {r.get('turns', '-')} | {r.get('tool_calls', 0)} | {r['status']} |")
    text = "\n".join(lines) + "\n"
    (REPO / "leaderboard.md").write_text(text)
    print(text)
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--models", default="")
    ap.add_argument("--limit", type=int, default=0)
    ap.add_argument("--rerun", action="store_true")
    ap.add_argument("--wall", type=int, default=1080, help="bridge wall cap seconds")
    ap.add_argument("--leaderboard-only", action="store_true")
    args = ap.parse_args()

    if args.leaderboard_only:
        leaderboard(REPO / "results")
        return

    manifest = json.loads((REPO / "manifest.json").read_text())
    models = manifest["models"]
    if args.models:
        want = {x.strip() for x in args.models.split(",")}
        models = [m for m in models if m["model"] in want]
        missing = want - {m["model"] for m in models}
        if missing:
            log(f"unknown models: {missing}")
    if args.limit:
        models = models[:args.limit]

    results_dir = REPO / "results"
    pending = []
    for m in models:
        if not args.rerun and (results_dir / f"{m['model']}.json").exists():
            continue
        pending.append(m)
    log(f"{len(pending)} models to test (wall cap {args.wall}s each)")

    ok = fail = 0
    for i, m in enumerate(pending, 1):
        log(f"=== [{i}/{len(pending)}] {m['model']} ({m['file_gb']}GB ctx={m['ctx']} "
            f"max_tok={m['max_tokens']} kv={m['kv_mode']}) ===")
        if not wait_settle():
            log("  memory did not settle; continuing anyway")
        try:
            rec = test_model(m, manifest, results_dir, args.wall)
        except Exception as e:  # noqa: BLE001
            rec = {"model": m["model"], "status": f"driver_error: {e}", "score": 0.0}
            finish(rec, REPO / "runs" / m["model"], results_dir)
        if rec.get("status") == "ok":
            ok += 1
        else:
            fail += 1
        log(f"DONE {m['model']}: status={rec.get('status')} score={rec.get('score')} "
            f"tps_gen={rec.get('tok_s_gen')} turns={rec.get('turns')} tools={rec.get('tool_calls')}")
        wait_settle(min_s=15, max_s=150)

    log(f"SWEEP COMPLETE: ok={ok} failed={fail}")
    leaderboard(results_dir)


if __name__ == "__main__":
    main()
