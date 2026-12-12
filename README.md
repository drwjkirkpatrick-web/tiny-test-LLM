# tiny-test-LLM

**Test name: `TTL-CLK-001`** — a local-LLM benchmark for the Jetson Orin Nano 8GB
zoos: every working model on this machine writes the *same* iterative Python
program, and the results are scored automatically.

## The task

Each model gets one identical prompt (`prompt_clock.txt`): build an **iterative
Python 3 program** (`clock.py`, stdlib only) that renders a **12-hour circular
analog clock** in the terminal as ASCII art, with **hour, minute, and second
hands** at the correct 12-hour-convention angles, redrawing once per simulated
second through a full 12-hour cycle (43,200 ticks), with `--time "HH:MM:SS"`
and `--ticks N` CLI flags. The official test name is given in the prompt and
must be embedded as `TEST_NAME = "TTL-CLK-001"` (models never invent one).

Models may use the bundled **Serena MCP tools** (create_text_file, read_file,
replace_content, list_dir, search_for_pattern, get_symbols_overview,
find_symbol) to write and verify the file — or ignore them and answer in
plain text, which the bridge salvages from the chat content.

## Scoring (`grader.py`, 0–10)

| Component | Pts | What it checks |
|---|---|---|
| compiles | 1.0 | `py_compile` clean |
| executes | 2.0 | three deterministic runs (`11:59:50`×15, `10:08:42`×3, `12:59:55`×10) render frames without crashing |
| animates | 1.0 | ≥2 distinct frames within one run |
| 12-hour behaviour | 2.0 | survives the 12:59:55 → 1:00:04 wrap; hour resets |
| structure | 2.0 | TEST_NAME constant, 3 named hands, distinct lengths, ring + 12 marks in frame, spec flags honored |
| code quality | 1.0 | functions, docstring, ≤300 lines, stdlib-only imports |
| test name | 1.0 | `TEST_NAME == "TTL-CLK-001"` |

Speed comes from llama-server `print_timing` lines (completion tokens / gen
wall time, prefill included — same definition as the zoo CSVs).

## Model selection & sizing (`build_manifest.py`)

Candidates come from the machine's zoos: the 67-file `load_verify.log`
(59 load-OK) plus models that completed the zoo 12-prompt suite. Excluded:
mmproj projectors, embedding models, chess fine-tunes, and the custom
clef/decider/botpsy experiment models. Context is sized per model from the
real KV-geometry table (jetson-llm-launch skill): weights ≥4 GB get q4_0 KV +
a "lite" tool set; otherwise f16 KV with `ctx = (4.3 GB − weights) / KV-per-token`,
capped at 24576 and each model's native window. `max_tokens = ctx − 1024` —
just under what the RAM allows. Sampling is the zoo suite standard:
temp 0.3, top-k 40, top-p 0.9, repeat penalty 1.1.

## Running

```bash
/usr/bin/python3.10 build_manifest.py          # rediscover models -> manifest.json
/usr/bin/python3.10 run_sweep.py               # full sweep (resumable)
/usr/bin/python3.10 run_sweep.py --models gemma2-2b,qwen2.5-3b --wall 600
/usr/bin/python3.10 run_sweep.py --leaderboard-only
```

Per model: `systemd-run --user --scope` launches `llama-server` (escapes the
Hermes worker memcg), the Serena agent bridge runs (≤10 turns, wall-capped),
`grader.py` scores the artifact, and one JSON lands in `results/` plus a line
in `metrics.jsonl`. Servers are killed and memory is allowed to settle
between models.

## Follow-on: the Serena + OpenUI coder stack (native MCP, no bridge venv)

2026-12-12 — what this repo's harness taught us is now a standalone stack
(**[drwjkirkpatrick-web/serena-openui-coder]**, setup directions in its README
and `docs/setup.pdf`):

- **llama-server hosts Serena natively** — `--mcp-servers-config` (Cursor-format
  JSON, stdio) makes the server discover all 29 Serena tools at warmup and
  execute model tool calls through `GET/POST /tools`. The client-side agent
  loop is ~100 lines (`scripts/run_quality_test.py` in that repo); the previous
  `agent_bridge.py` approach here (manual MCP session via `~/.venvs/serena-bridge`)
  still works for allowlist-style sweeps, but the native route is the new default.
- **OpenUI rides the same server** — `OPENAI_BASE_URL=http://127.0.0.1:8091/v1`
  fills its model dropdown from llama-server; one llama-server feeds both the
  visual UI generator (:7878) and the repo-editing coder loop.
- Underway as of 2026-12-12: quality test `SOC-XMAS-001` — the E4B-QAT build at
  ctx 8192 writes a complete 2D Christmas action game (`christmas_action.html`)
  into the new repo's `workspace/xmas-test-001/` from a 2,387-character prompt,
  graded by 10 programmatic components (HTML parse, canvas/rAF/keyboard,
  enemy + collectible + mechanic markers, states, theme, `node --check`).

## Files

- `prompt_clock.txt` — the verbatim task prompt (test name included)
- `system_prompt.txt` — agent persona
- `agent_bridge.py` — Serena agent bridge (tool allowlist, tools-unsupported
  retry, wall-clock guard, partial-output salvage, per-turn usage records)
- `grader.py` — the 0–10 quality scorer
- `build_manifest.py` — zoo discovery + per-model context sizing
- `run_sweep.py` — resumable sweep driver + leaderboard builder
- `fixup_timings.py` — post-sweep tok/s recompute from bridge API timings
  (rebuilds `results/*.json` and `leaderboard.md`; immune to server-log
  buffer flush loss)
- `manifest.json` — the working-model list with per-model serving config
- `results/*.json`, `metrics.jsonl` — one record per model
- `runs/<model>/` — artifacts: `clock.py`, `agent_log.json`, `grade.json`,
  `bridge_result.json`, `server.log` (kept local; `runs/` is gitignored)
- `leaderboard.md` — generated final ranking

## Results (2026-12-12 sweep)

All **56/56** working zoo models completed the task — full ranking in
[`leaderboard.md`](leaderboard.md), raw data in `results/` + `metrics.jsonl`.
Mean score 1.77/10: this task (a correct, animated 3-hand 12-hour clock via a
cramped-context agent loop) is hard for small models. Top 5: NeoHorse-1-4B
(7.75), smallthinker-3b (7.55 @ 23 t/s), gemma-4-E4B-qat-UD (7.25 — the only
full 10-turn Serena agentic run), lfm2.5-2.6b (6.3), Qwen3-4B (6.3).

## Known harness pitfalls (found and fixed during the sweep)

- **Empty-prompt renders**: in llama-server v1.1.1, an explicit
  `--chat-template <name>` combined with `--jinja` silently rendered a
  3-4-token prompt for gemma/llama3/phi3 template names — the model never saw
  the task and "generated from nothing". Fix: never pass `--chat-template`;
  embedded GGUF templates render correctly for every arch tested. The driver
  now flags any run whose total `prompt_n < 150` as `empty_prompt`.
- **KV + weights OOM at load**: 2.5GB-weight models at ctx 24576 f16 KV can
  fail deterministically (`NvMapMemAllocInternalTagged error 12`) — the 1GB
  compute-buffer alloc doesn't fit alongside the gateway. Fix: clamp those to
  ctx 12288 (recorded in `manifest.json` → `sizing_note`).
- **GPU-settle**: servers launched back-to-back can stage into a
  still-releasing GPU; the driver waits for MemAvailable to settle between
  models.
- **Single-shot whole-game tool-call JSON truncation** (reproduced in the
  native-MCP stack, 2026-12-12): at ctx 8192 with a 5,400-token turn budget,
  gemma-4-E4B-QAT tried to write an entire game inside ONE
  `create_text_file` arguments-string → hit `finish=length` mid-JSON →
  llama-server `Failed to parse tool call arguments as JSON`
  (`json.exception.parse_error.101`) → Serena created a 0-byte artifact, and
  the FOLLOW-UP turn replayed the truncated 5,400-token message and overflowed
  context → HTTP 500. Fix (and standing rule): build in stages — turn 1 writes
  a small working skeleton with named markers (`/*__SECTION__*/`), every later
  turn swaps exactly one marker with one `replace_content`; size per-turn
  budgets so generated content + replay stay under ctx; the driver compacts
  history when `prompt_tokens > 0.89 × ctx`. This is the staged-build protocol
  already used by `lfm3-serena-html-test`; it is now the default in the
  serena-openui-coder driver too.
- **Native-MCP route gotchas** (llama-server tools API): `GET /tools` entries
  are keyed `tool` (not `name`) with the OpenAI schema under
  `definition.function`; tool names are server-prefixed (`serena_create_text_file`);
  `POST /tools` takes `{"tool": ..., "params": {...}}` with MCP arg names
  (`relative_path`/`content`, not `file_path`/`text`). Filtering on the wrong
  key silently sends no tools and the model improvises dead tool-call text.

Bridge needs the `serena-bridge` venv (`~/.venvs/serena-bridge`) — mcp, httpx,
pyyaml — plus Serena 2.x (`~/.local/bin/serena`) and llama.cpp v1.1.1-dev.

