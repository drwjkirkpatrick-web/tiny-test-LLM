#!/usr/bin/env python3
"""
tiny-test-LLM manifest builder.

Discovers every candidate LLM GGUF across this machine's zoos, filters to the
KNOWN-WORKING set, and emits manifest.json with per-model serving config
sized so that (weights + KV + CUDA overhead) stays under the ~4.7GB Jetson
budget with the gateway resident (jetson-llm-launch rules).

Working-set sources:
  1. ~/models/load_verify.log  -> 67-model llama-cli load verification,
     "OK" lines are known-good files (59).
  2. ~/projects/jetson-model-zoo/results/ -> models that completed the zoo
     12-prompt suite (adds the 2026-12-10 batch: dr-tulu2-4b, occ-4b, ...).
Excluded: mmproj projectors, embedding models, chess fine-tunes, and the
custom decision/clef/botpsy experiment models (not general instruct LLMs).

KV sizing uses the real per-token KV bytes from jetson-llm-launch ->
references/model-kv-geometry.md (fallback 57,344 B/tok), budget:
    kv_budget = 4.0GB - file_GB   (leaves 0.4 CUDA + 0.3 safety of 4.7)
    ctx = clamp(kv_budget / kv_per_token, floor 512, cap 24576)
    max_tokens = ctx - 1024  ("just under the max the RAM allows")
"""
import json
import os
import re
from pathlib import Path

HOME = Path.home()
ZOO = HOME / "projects/jetson-model-zoo"
VERIFY_LOG = HOME / "models/load_verify.log"

# model-zoo chat-template registry (from eval_harness.py MODEL_CONFIGS);
# filename -> template ("-" = embedded template via --jinja)
ZOO_TEMPLATES = {
    "gemma3-1b.gguf": "gemma", "Llama-3.2-1B-Instruct.Q4_K_M.gguf": "llama3",
    "deepseek-r1-1.5b.gguf": "chatml", "Qwen3-1.7B.Q4_K_M.gguf": "chatml",
    "Qwen_Qwen3.5-2B-Q4_K_M.gguf": "chatml", "granite3.2-2b.gguf": "chatml",
    "gemma2-2b.gguf": "gemma", "stablelm-zephyr.gguf": "chatml",
    "lfm2.5-2.6b.gguf": "chatml", "qwen2.5-3b.gguf": "chatml",
    "qwen2.5-coder-3b.gguf": "chatml", "llama3.2-3b-bench.gguf": "llama3",
    "Llama-3.2-3B-Instruct.Q4_K_M.gguf": "llama3", "hermes3-3b-q4.gguf": "chatml",
    "hermes3-3b-q5.gguf": "chatml", "granite4-3b.gguf": "chatml",
    "granite4.1-3b.gguf": "chatml", "granite-4.2-3b-Q4_K_M.gguf": "chatml",
    "HuggingFaceTB_SmolLM3-3B-Q4_K_M.gguf": "chatml", "phi3-3.8b.gguf": "phi3",
    "Phi-4-mini-instruct.Q4_K_M.gguf": "phi3", "smallthinker-3b.gguf": "chatml",
    "ministral-3b-instruct-q5_k_m.gguf": "chatml",
    "Ministral-3-3B-Reasoning-2512-Q4_K_M.gguf": "chatml",
    "deepseek-r1-7b.gguf": "chatml", "gemma-4-E2B-it-Q4_K_M.gguf": "chatml",
    "gemma-3n-E2B-it-Q4_K_M.gguf": "chatml",
    "allenai_DR-Tulu2-4B-Q4_K_M.gguf": "chatml", "OCC-4B-Q4_K_M.gguf": "chatml",
    "granite-vision-5.0-4b-Q4_K_M.gguf": "-", "rwkv7-g1m-2.9b-Q4_K_M.gguf": "chatml",
    "rwkv7-g1m-2.9b-Q8_0.gguf": "chatml", "rwkv7-2.9B-world-q8_0.gguf": "chatml",
    "Nanbeige4.3-3B-Q4_K_M.gguf": "-", "Nemotron-3.5-Bolt-E2B-Q4_K_M.gguf": "-",
    "Nemotron-3.5-Bolt-E4B-Q4_K_M.gguf": "-",
}

# real KV bytes/token (f16) from model-kv-geometry.md; keyed by filename substring
KV_PER_TOK = [
    ("llama-3.2-1b", 32768), ("Llama-3.2-1B", 32768),
    ("qwen3-1.7b", 57344), ("Qwen3-1.7B", 57344),
    ("qwen3.5-2b", 57344), ("Qwen_Qwen3.5-2B", 57344), ("qwen3.5-2b-q80", 57344),
    ("granite-3.0", 40960), ("granite3.0", 40960),
    ("granite-3.2", 40960), ("granite3.2", 40960),
    ("granite-4.0", 40960), ("granite-4.1", 40960), ("granite4.1", 40960),
    ("granite-4.2", 40960), ("granite4.2", 40960), ("granite4-3b", 40960),
    ("granite3-dense", 40960),
    ("minicpm5", 21504), ("MiniCPM5", 21504),
    ("gemma-4-e2b", 35840), ("gemma-4-E2B", 35840), ("gemma4-e2b", 35840),
    ("gemma-4-e4b", 35840), ("gemma-4-E4B", 35840),
    ("gemma-3n", 30720), ("gemma3n", 30720),
    ("smollm3", 36864), ("SmolLM3", 36864),
    ("qwen2.5-3b", 18432), ("qwen2.5-coder-3b", 18432),
    ("llama3.2-3b", 57344), ("Llama-3.2-3B", 57344),
    ("hermes3-3b", 57344), ("hermes-3-3b", 57344),
    ("phi3-3.8b", 196608), ("phi-3-3.8b", 196608),
    ("phi-4-mini", 49152), ("Phi-4-mini", 49152),
    ("qwen3-4b", 73728), ("Qwen3-4B", 73728),
    ("spark-x2.5", 73728), ("Spark-X2.5", 73728),
    ("qwen3.5-4b", 67584), ("Qwen_Qwen3.5-4B", 67584),
    ("nemotron", 36864), ("Nemotron", 36864),
    ("smallthinker", 36864),
    ("ministral", 57344), ("Ministral", 57344),
    ("mistral-7b", 65536), ("mistral7b", 65536),
    ("qwen2.5-7b", 65536), ("qwen2.5-coder-7b", 65536),
    ("llama-3.1-8b", 65536), ("llama3.1-8b", 65536),
    ("deepseek-r1-7b", 65536), ("deepseek-r1-distill-llama-8b", 65536),
    ("deepseek-r1-distill-qwen-7b", 65536), ("deepseek-r1-1.5b", 57344),
    ("tiny-aya", 24576), ("tiny-aya-global", 24576),
    ("stablelm", 327680),
    ("orca-mini", 337920),
    ("qwen3.5-9b", 67584), ("Qwen_Qwen3.5-9B", 67584),
    ("ornith", 65536), ("Ornith", 65536),
    ("lfm2.5", 40960), ("LFM2.5", 40960), ("lfm3", 11264), ("LFM3", 11264),
    ("medgemma", 35840), ("shieldstral", 57344), ("Shieldstral", 57344),
    ("rwkv7", 32768), ("RWKV", 32768),
    ("lythri", 57344), ("Lythri", 57344),
    ("neohorse", 73728), ("NeoHorse", 73728),
    ("nanbeige", 57344), ("Nanbeige", 57344),
    ("vibethinker", 57344), ("VibeThinker", 57344),
    ("agents-a1", 73728), ("Agents-A1", 73728),
    ("aion", 49152), ("Aion", 49152),
    ("dr-tulu2", 57344), ("DR-Tulu2", 57344), ("allenai_DR", 57344),
    ("occ-4b", 73728), ("OCC-4B", 73728),
    ("clef-flash", 65536), ("decider", 49152), ("botpsy", 32768),
]

# native context caps known to be lower than memory would allow
NATIVE_CTX_CAP = {
    "gemma2-2b": 8192, "gemma-2-2b": 8192,
    "granite3.2-2b": 4096, "granite-3.2-2b": 4096, "granite-3.0-2b": 4096,
    "granite3.0": 4096,
    "phi3-3.8b": 4096, "phi-3-3.8b": 4096,
    "stablelm-zephyr": 4096,
    "orca-mini-3b": 4096,
    "gemma3-1b": 32768,
    "minicpm5": 4096, "MiniCPM5": 4096,
    "rwkv7": 8192,
    "granite4.1-3b": 4096, "granite-4.1-3b": 4096, "granite4-3b": 4096,
}

# absolute exclusions: not general-purpose instruct LLMs / not loadable text models
EXCLUDE_SUBSTR = [
    "mmproj", "embedding", "chess-smol", "smollm2-135m-chess",
    "clef-flash", "decider", "botpsy",
]

BUDGET_GB = 4.3  # of the ~4.7GB ceiling; the rest is CUDA overhead + safety
CTX_CAP = 24576
CTX_LADDER = [24576, 16384, 12288, 8192, 6144, 4096, 3072, 2048, 1536, 1024, 512]


def kv_per_token(fname: str) -> int:
    for sub, kv in KV_PER_TOK:
        if sub.lower() in fname.lower():
            return kv
    return 57344


def native_cap(fname: str):
    for sub, cap in NATIVE_CTX_CAP.items():
        if sub.lower() in fname.lower():
            return cap
    return None


def size_ctx(file_gb: float, fname: str) -> dict:
    """Sizing rules (jetson-llm-launch geometry):
    - weights >= 4.0GB: q4_0 KV (head_dim%32==0 for all such arches here),
      ctx clamped to 4096, lite tool set (context is prompt-cramped)
    - else f16 KV: ctx = kv_budget / kv_per_token from the real table
    max_tokens = ctx - 1024  -> 'just under the max the RAM allows'"""
    kvt = kv_per_token(fname)
    cap = native_cap(fname)
    kv_budget_bytes = max(0.05, BUDGET_GB - file_gb) * 1e9
    if file_gb >= 4.0:
        raw = (kv_budget_bytes / kvt) * 2.0  # q4_0 halves KV bytes
        ctx = CTX_LADDER[-1]
        for step in CTX_LADDER:
            if step <= raw:
                ctx = step
                break
        ctx = max(2048, min(4096, ctx, cap or 4096))
        return {"ctx": ctx, "max_tokens": max(1024, ctx - 1024),
                "kv_per_token": kvt, "kv_mode": "q4_0", "lite_tools": True}
    raw = kv_budget_bytes / kvt
    ctx = CTX_LADDER[-1]
    for step in CTX_LADDER:
        if step <= raw:
            ctx = step
            break
    ctx = min(ctx, CTX_CAP, cap or CTX_CAP)
    return {"ctx": ctx, "max_tokens": max(256, ctx - 1024),
            "kv_per_token": kvt, "kv_mode": "f16", "lite_tools": ctx <= 4096}


def discover() -> list:
    entries = {}
    by_name = {}  # dedupe same basename across zoo copies; prefer new-zoo path

    def add(path: Path, source: str):
        if path.suffix != ".gguf" or not path.exists():
            return
        name = path.name
        if any(x.lower() in name.lower() for x in EXCLUDE_SUBSTR):
            return
        key = str(path.resolve())
        if key in entries:
            entries[key]["sources"].add(source)
            return
        file_gb = path.stat().st_size / 1e9
        sizing = size_ctx(file_gb, name)
        model_name = name.removesuffix(".gguf")
        if model_name in by_name:
            # same model in two zoo copies: keep the new-zoo one, else first
            old_path = by_name[model_name]["file"]
            if "new-zoo" in old_path or "new-zoo" not in str(path):
                entries[key] = {"_skip_dup": True}
                return
            old_key = [k for k, v in entries.items() if v.get("model") == model_name][0]
            del entries[old_key]
        entries[key] = {
            "model": model_name,
            "file": str(path), "file_gb": round(file_gb, 2),
            "template": ZOO_TEMPLATES.get(name, "-"),
            "sources": {source}, **sizing,
        }
        by_name[model_name] = entries[key]

    # 1) load verification OK lines
    if VERIFY_LOG.exists():
        for line in VERIFY_LOG.read_text(errors="replace").splitlines():
            m = re.search(r"\] OK\s+(\S+\.gguf)", line)
            if m:
                fname = Path(m.group(1)).name
                for root in (HOME / "models", ZOO):
                    hits = list(root.rglob(fname))
                    if hits:
                        for h in hits:
                            add(h, "load_verify")
                        break

    # 2) zoo result files (models that completed the 12-prompt suite)
    res_dir = ZOO / "results"
    if res_dir.exists():
        seen = set()
        for p in sorted(res_dir.glob("*_t*.json")):
            seen.add(p.name.split("_t")[0] + ".gguf")
        # map model_key -> filename from eval_harness
        import ast as _ast
        text = (ZOO / "eval_harness.py").read_text()
        m = re.search(r"MODEL_CONFIGS\s*=\s*\{(.*?)\n\}", text, re.S)
        if m:
            try:
                configs = _ast.literal_eval("{" + m.group(1) + "}")
            except Exception:  # noqa: BLE001
                configs = {}
            for key, spec in configs.items():
                fname = spec[0]
                if fname in seen:
                    for root in (HOME / "models", ZOO):
                        hits = list(root.rglob(fname))
                        if hits:
                            for h in hits:
                                add(h, "zoo_results")
                            break

    out = []
    for e in entries.values():
        if e.get("_skip_dup"):
            continue
        e["sources"] = sorted(e["sources"])
        out.append(e)
    out.sort(key=lambda e: e["model"].lower())
    return out


if __name__ == "__main__":
    models = discover()
    manifest = {
        "test_name": "TTL-CLK-001",
        "budget_gb": BUDGET_GB,
        "sampling": {"temp": 0.3, "top_k": 40, "top_p": 0.9, "repeat_penalty": 1.1},
        "bridge": {"max_turns": 10, "wall_seconds": 1080},
        "models": models,
    }
    out = Path(__file__).resolve().parent / "manifest.json"
    out.write_text(json.dumps(manifest, indent=2))
    print(f"manifest: {len(models)} models -> {out}")
    for e in models:
        print(f"  {e['model']:<40} {e['file_gb']:>5.1f}GB ctx={e['ctx']:>5} max_tok={e['max_tokens']:>5} "
              f"kv={e['kv_mode']:<4} tmpl={e['template']:<7} lite={int(e['lite_tools'])} src={','.join(e['sources'])}")
