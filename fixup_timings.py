#!/usr/bin/env python3
"""
Post-sweep fixup: recompute tok/s for every ok model from the bridge's
API-reported timings (prompt_n/prompt_ms, predicted_n/predicted_ms) —
authoritative per-request numbers, immune to server-log buffer flush loss.
Server-log parse is kept only as fallback when a model produced no API
timings. Rebuilds results/*.json fields and leaderboard.md.
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent))
from run_sweep import REPO, leaderboard  # noqa: E402


def api_timings(run_dir: Path) -> dict:
    p = run_dir / "bridge_result.json"
    if not p.exists():
        return {}
    try:
        b = json.loads(p.read_text())
    except Exception:  # noqa: BLE001
        return {}
    prompt_n = prompt_ms = gen_n = gen_ms = 0.0
    for t in b.get("timings") or []:
        prompt_n += t.get("prompt_n") or 0
        prompt_ms += t.get("prompt_ms") or 0
        gen_n += t.get("predicted_n") or 0
        gen_ms += t.get("predicted_ms") or 0
    out = {}
    if prompt_n and prompt_ms:
        out["tok_s_prompt"] = round(prompt_n / (prompt_ms / 1000.0), 2)
        out["prompt_tokens"] = int(prompt_n)
    if gen_n and gen_ms:
        out["tok_s_gen"] = round(gen_n / (gen_ms / 1000.0), 2)
        out["gen_tokens"] = int(gen_n)
    out["tps_source"] = "api_timings" if out else "server_log"
    return out


def main():
    results = REPO / "results"
    fixed = 0
    for p in sorted(results.glob("*.json")):
        r = json.loads(p.read_text())
        if r.get("status") != "ok":
            p.write_text(json.dumps({**r, "score": r.get("score", 0.0)}, indent=2, default=str))
            continue
        t = api_timings(REPO / "runs" / r["model"])
        if t.get("tok_s_gen"):
            if r.get("tok_s_gen") != t["tok_s_gen"]:
                fixed += 1
            r.update(t)
        else:
            r["tps_source"] = "server_log"
        p.write_text(json.dumps(r, indent=2, default=str))
    print(f"recomputed tok/s for {fixed} models (api timings)")
    leaderboard(results)


if __name__ == "__main__":
    main()
