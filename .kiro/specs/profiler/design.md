# Design: Milestone 2 — `llmlens profile`

Implements `requirements.md` in this folder. Requirement numbers are cited as `R<n>.<m>`.

## 1. Overview

```text
                     llmlens profile MODEL
                              |
                              v
+------------------------------------------------------------------+
| cli.py        argparse, output table / JSON, exit codes          |
+------------------------------------------------------------------+
                              |
                              v
+------------------------------------------------------------------+
| profiler.py   orchestrates one run: fingerprint -> gguf -> ramp  |
|               -> cliff -> store. Owns the step loop.             |
+------------------------------------------------------------------+
   |            |               |               |             |
   v            v               v               v             v
hardware.py  backend.py     prompts.py     telemetry.py   gguf.py
fingerprint  Ollama HTTP    filler text,   sampler thread runs
(/proc,      streaming      calibration,   (nvidia-smi    gguf-inspect
nvidia-smi)  client         nonce          loop + /proc)
                              |
                              v
                 cliff_detector.py (pure)  ->  storage.py (SQLite)
```

`profiler.py` is the only module that knows the order of operations. Every other module does one job and can be tested alone. This module is not in the PLAN layout; without it, the orchestration would end up inside `cli.py`, which is hard to test.

## 2. Key decision: where Ollama runs

You installed Ollama on **Windows**, and llmlens will run in **WSL2 Ubuntu**. That causes two problems:

1. **Networking.** By default WSL2 has its own network, so `127.0.0.1:11434` inside Ubuntu is not Windows' Ollama. (`ollama.exe` worked earlier because it is itself a Windows program.)
2. **RAM and swap measurement.** `/proc/meminfo` inside WSL2 measures the Ubuntu virtual machine, not Windows. When Windows Ollama spills layers into system RAM, that happens in Windows memory, which llmlens would not see. (GPU numbers are fine: `nvidia-smi` in WSL2 reports the whole GPU.)

| Option | Networking | RAM/swap measured correctly | Cost |
|---|---|---|---|
| **A. Run Ollama inside WSL2** (recommended) | `localhost` just works | Yes, same OS | One install command; models are downloaded again inside Ubuntu (~1.9 GB each). Stop Windows Ollama while profiling so both don't hold the GPU. |
| B. Keep Windows Ollama + WSL "mirrored" networking | Works after a `.wslconfig` edit and restart | **No**, only GPU data is correct | No re-download |
| C. Run llmlens with Windows Python | Works | Yes | `gguf-inspect` needs a Windows build, which is untested |

**Design assumes A.** B still runs: `doctor` warns that RAM/swap readings describe WSL, not the Ollama process, and the warning is saved with every run. Only the `swap_growth` rule is then unreliable. The other three cliff rules, which matter most, still work.

Setup for A, done once on the laptop (shown here so you can check it before approving):

```bash
curl -fsSL https://ollama.com/install.sh | sh     # Ollama for Linux, uses the GPU via WSL CUDA
# quit Windows Ollama from the tray icon first
ollama serve &                                    # if the installer did not start it
ollama pull qwen2.5:3b-instruct-q4_K_M
```

## 3. File layout

```text
pyproject.toml
llmlens/
├── __init__.py          # __version__ = "0.1.0"
├── __main__.py          # python -m llmlens
├── cli.py               # argparse: profile, inspect, doctor
├── profiler.py          # run orchestration
├── backend.py           # Ollama client (generate stream, ps, show, version)
├── prompts.py           # filler, nonce, calibration math
├── telemetry.py         # Sample, GPU line parser, Sampler thread
├── hardware.py          # fingerprint
├── gguf.py              # locate + run gguf-inspect, validate schema
├── cliff_detector.py    # pure detection rules
├── storage.py           # SQLite schema, migrations, queries
└── stats.py             # median, safe division (shared helpers)
tests/
├── conftest.py          # fake Ollama transport, fake clock, fake GPU/memory
├── test_backend.py      # incl. real http.client against a local test server
├── test_prompts_stats.py
├── test_telemetry.py
├── test_cliff_detector.py
├── test_storage_gguf_hw.py
└── test_profile_e2e.py
```

## 4. Module designs

### 4.1 `backend.py` — Ollama client

```python
@dataclass(frozen=True)
class GenerateResult:
    ttft_ms: float | None          # None if no token arrived
    first_token_t: float | None    # monotonic seconds
    last_token_t: float | None
    response_text: str
    prompt_eval_count: int | None
    prompt_eval_cached_count: int
    prompt_eval_duration_ns: int | None
    eval_count: int | None
    eval_duration_ns: int | None
    load_duration_ns: int | None
    total_duration_ns: int | None
    done_reason: str | None

@dataclass(frozen=True)
class LoadedModel:
    name: str; size: int; size_vram: int; context_length: int | None

class BackendError(Exception): ...          # HTTP, timeout, stream errors
class ModelNotFound(BackendError): ...

class OllamaClient:
    def __init__(self, host: str, timeout_s: float,
                 transport: Transport | None = None,   # http.client by default
                 clock: Callable[[], float] = time.monotonic,
                 on_event: Callable[[str], None] | None = None): ...
    def version(self) -> str
    def show(self, model: str) -> dict        # raises ModelNotFound on 404
    def ps(self) -> list[LoadedModel]
    def generate(self, model: str, prompt: str, options: dict) -> GenerateResult
```

- `generate` reads the response line by line through `Transport.stream_lines`. Each line is one JSON object (NDJSON).
- The first chunk with a non-empty `response` sets `first_token_t` and calls `on_event("decode")`, which lets the sampler label samples. Every non-empty chunk updates `last_token_t`.
- A line with an `"error"` key, a line that isn't JSON, or a stream ending without `"done": true` raises `BackendError`.
- `transport` is injected so tests use a scripted fake. `clock` is injected so tests control timing.

**Why measure TTFT ourselves and also keep Ollama's durations.** Ollama's `prompt_eval_duration` counts only GPU/CPU work, so it gives clean prefill speed. TTFT is what a user feels: network + queueing + prefill. Keeping both shows where time goes.

### 4.2 `prompts.py`

```python
WORDS: tuple[str, ...]                     # ~400 plain English words, built in
def filler(n_chars: int, seed: int) -> str  # random.Random(seed) word sequence, sentences of 8-16 words
def build_prompt(nonce: str, body: str) -> str
def target_tokens(context: int, num_predict: int, margin: int = 64) -> int
def chars_for_tokens(tokens: int, chars_per_token: float) -> int
def within(measured: int, target: int, tol: float = 0.10) -> bool
```

`build_prompt` returns:

```text
[run 7 step 4096 rep 1 id 3f9a2c]
Read the following notes.

<filler>

Now continue writing these notes in the same style for as long as you can.
```

Calibration (R3.3–3.4), done by `profiler.py`: send ~1,000 characters, compute `chars_per_token = len(prompt) / prompt_eval_count`, then size each step's prompt. The template overhead is absorbed into the 64-token margin. If the measurement misses by more than 10%, one corrected retry uses the measured ratio for that step.

### 4.3 `telemetry.py`

```python
@dataclass(frozen=True)
class Sample:
    t_ms: int; context: int | None; phase: str
    vram_used_mib: int | None; vram_total_mib: int | None
    gpu_util_pct: int | None; gpu_temp_c: int | None
    ram_used_mib: int; swap_used_mib: int

def parse_gpu_line(line: str) -> GpuReading | None   # "1234, 4096, 87, 61" -> values; "[N/A]" -> None

class NvidiaSmiStream:          # wraps the long-running `nvidia-smi ... -lms N`
    def start(self) -> bool     # False if nvidia-smi missing
    def latest(self) -> GpuReading | None   # most recent line, read by a reader thread
    def stop(self) -> None      # terminate, wait 2 s, then kill

class Sampler:
    def __init__(self, interval_ms, gpu: GpuSource, mem: MemSource, clock, sink): ...
    def set_context(self, context: int | None) -> None
    def set_phase(self, phase: str) -> None
    def mark(self) -> int        # returns current sample index (repeat window start/end)
    def start(self) -> None; def stop(self) -> None
    def window(self, start: int, end: int) -> list[Sample]
```

- One sampler thread wakes every interval (using `threading.Event.wait`, so `stop()` is instant), takes the latest GPU reading plus `/proc/meminfo` RAM/swap, and appends a `Sample`.
- Shared state (`context`, `phase`, sample list) is protected by one `threading.Lock`.
- `sink` receives batches for SQLite every ~1 s (R8.6). The SQLite connection stays on the main thread: the sampler only fills a queue, and the profiler drains it between requests and during waits.
- `NvidiaSmiStream` is used as a context manager, so the subprocess is stopped even on Ctrl+C (R5.9).

### 4.4 `hardware.py`

`fingerprint(run_cmd=subprocess.run, read_text=Path.read_text) -> dict`. Reads `/proc/cpuinfo` (`model name`), `/proc/version` (WSL check), `/proc/meminfo` totals, `platform`, and `nvidia-smi --query-gpu=name,memory.total,driver_version --format=csv,noheader,nounits` (5 s timeout). Missing pieces become `null`.

### 4.5 `gguf.py`

```python
def find_binary(env=os.environ, repo_root=..., which=shutil.which) -> Path | None
def path_from_modelfile(modelfile: str) -> Path | None    # parses the "FROM /..." line
def inspect(binary: Path, gguf: Path, contexts: list[int], run_cmd=subprocess.run) -> dict
```

`inspect` runs with a 30 s timeout, parses stdout as JSON, and requires `schema_version == 1`. On any failure it raises `GgufInspectError` with the `error.code` from stderr when present. `profiler.py` turns that into a warning.

### 4.6 `cliff_detector.py`

```python
VRAM_FULL_FRACTION = 0.92
SWAP_GROWTH_MIB = 256
SPEED_DROP_FRACTION = 0.40      # flag when decode < (1 - 0.40) x baseline

@dataclass(frozen=True)
class StepSummary:
    context: int; ok: bool
    decode_tps: float | None
    peak_vram_mib: int | None; vram_total_mib: int | None
    peak_swap_mib: int | None
    size: int | None; size_vram: int | None

@dataclass(frozen=True)
class CliffResult:
    cliff_context: int | None
    safe_context: int | None
    baseline_context: int | None
    flags: dict[int, list[str]]          # context -> ["offload", "speed_drop", ...]
    speed_ratio: dict[int, float | None]
    notes: list[str]
    thresholds: dict[str, float]

def detect(steps: list[StepSummary], baseline_swap_mib: int | None) -> CliffResult
```

`safe_context` is the largest successful context below `cliff_context`. If there is no cliff, it is the largest successful context.

**Why four rules.** Ollama decides at load time how many layers fit in VRAM, so `offload` is the most direct signal. `vram_full` catches the NVIDIA Windows driver's "system memory fallback", where CUDA quietly spills into shared RAM without Ollama knowing (this also applies inside WSL2). `speed_drop` catches what the user feels whatever the cause. `swap_growth` catches the whole machine running out of RAM.

### 4.7 `storage.py`

Schema version 1:

```sql
CREATE TABLE runs (
  id INTEGER PRIMARY KEY,
  kind TEXT NOT NULL,                 -- 'profile' (Milestone 3 adds 'eval')
  model TEXT NOT NULL,
  backend TEXT NOT NULL, backend_url TEXT NOT NULL, backend_version TEXT,
  llmlens_version TEXT NOT NULL,
  started_at TEXT NOT NULL, finished_at TEXT,      -- ISO 8601 UTC
  status TEXT NOT NULL,               -- running | completed | partial | failed | interrupted
  hardware_json TEXT NOT NULL, settings_json TEXT NOT NULL,
  model_details_json TEXT, gguf_json TEXT,
  baseline_json TEXT,                 -- pre-load VRAM/RAM/swap
  cliff_json TEXT, warnings_json TEXT NOT NULL DEFAULT '[]'
);
CREATE TABLE profile_steps (
  id INTEGER PRIMARY KEY,
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  context_length INTEGER NOT NULL, repeat INTEGER NOT NULL,  -- repeat 0 = step-level row for errors/skips
  status TEXT NOT NULL,                                      -- ok | error | skipped
  prompt_tokens INTEGER, cached_tokens INTEGER, eval_tokens INTEGER,
  ttft_ms REAL, prompt_tps REAL, decode_tps REAL, wall_decode_tps REAL,
  load_ms REAL, total_ms REAL, done_reason TEXT,
  size_bytes INTEGER, size_vram_bytes INTEGER, ollama_context_length INTEGER,
  peak_vram_mib INTEGER, peak_ram_mib INTEGER, peak_swap_mib INTEGER,
  peak_gpu_temp_c INTEGER, mean_gpu_util_pct REAL,
  predicted_mib REAL, low_confidence INTEGER NOT NULL DEFAULT 0,
  error TEXT, warnings_json TEXT NOT NULL DEFAULT '[]',
  UNIQUE (run_id, context_length, repeat)
);
CREATE TABLE samples (
  run_id INTEGER NOT NULL REFERENCES runs(id) ON DELETE CASCADE,
  t_ms INTEGER NOT NULL, context_length INTEGER, phase TEXT NOT NULL,
  vram_used_mib INTEGER, vram_total_mib INTEGER, gpu_util_pct INTEGER, gpu_temp_c INTEGER,
  ram_used_mib INTEGER, swap_used_mib INTEGER
);
CREATE INDEX samples_run ON samples(run_id, t_ms);
```

- `open_db(path)` sets `PRAGMA foreign_keys=ON` and `journal_mode=WAL`, then migrates (R8.3). Migrations are a list of SQL scripts indexed by version.
- Large structured data (hardware, gguf output, cliff result) is stored as JSON text. These fields are read whole, never filtered on, so separate tables would add complexity for nothing.
- A 5-context × 2-repeat run at 250 ms over ~10 minutes makes about 2,400 samples (~150 KB), which is fine for SQLite.

### 4.8 `profiler.py` — run flow

```text
1. fingerprint hardware; client.version(); client.show(model)  -> exit 2 / 3 on failure
2. resolve gguf (R6) -> predictions per context, or warning
3. create run row (status running); take baseline sample
4. start sampler (and nvidia-smi stream)
5. calibrate chars_per_token
6. for each context C (ascending):
     skip if C > model max (R4.9)
     warm-up request (phase warmup)
     for repeat 1..N:
        start = sampler.mark(); phase prefill
        result = client.generate(...)          # on_event switches phase to decode
        end = sampler.mark(); phase idle
        loaded = client.ps()
        compute speeds + window peaks; resize-and-retry once if tokens off by >10%
        store row; print progress line
     on BackendError: store step error, continue
7. stop sampler, flush samples
8. cliff = detect(...); update run (status, cliff, warnings, finished_at)
9. return RunSummary -> cli prints table or JSON
```

Ctrl+C: a `try/finally` stops the sampler, flushes samples, and marks the run `interrupted` (exit 130).

### 4.9 `cli.py`

- `argparse` with sub-commands `profile`, `inspect`, `doctor`.
- `--contexts` is parsed into sorted unique ints, and range errors exit 1.
- Table: fixed-width columns with plain text, no colour libraries. Example of the expected output on a GTX 1650 (numbers are illustrative):

```text
model qwen2.5:3b-instruct-q8_0   GPU GeForce GTX 1650 (4096 MiB)   Ollama 0.13.x
 ctx   prompt  TTFT ms  prefill t/s  decode t/s  vs base  VRAM peak/total  in VRAM  predicted  flags
 512      390      210       1850.0        24.1     100%      3620/4096     100%       3,398 -
 2048    1910      980       1950.0        23.4      97%      3760/4096     100%       3,476 -
 4096    3950     2400       1640.0        12.8      53%      4010/4096      86%       3,584 offload, vram_full, speed_drop

Hardware cliff at 4096 tokens: Ollama kept only 86% of the model in VRAM, and decode speed fell to 53% of the 512-token speed.
Safe context on this machine: 2048 tokens.
run 3 saved to ~/.llmlens/results.db
```

### 4.10 `--json` output (stable contract, `schema_version: 1`)

```json
{
  "schema_version": 1,
  "run_id": 3,
  "status": "completed",
  "model": "qwen2.5:3b-instruct-q8_0",
  "hardware": { "gpu": { "name": "NVIDIA GeForce GTX 1650", "vram_total_mib": 4096 }, "...": "..." },
  "steps": [
    { "context_length": 512, "status": "ok", "prompt_tokens": 390, "ttft_ms": 210.0,
      "prompt_tps": 1850.0, "decode_tps": 24.1, "speed_ratio": 1.0,
      "peak_vram_mib": 3620, "size_bytes": 3600000000, "size_vram_bytes": 3600000000,
      "predicted_mib": 3398.0, "flags": [], "warnings": [] }
  ],
  "cliff": { "cliff_context": 4096, "safe_context": 2048, "baseline_context": 512,
             "thresholds": { "vram_full_fraction": 0.92, "swap_growth_mib": 256, "speed_drop_fraction": 0.4 } },
  "warnings": []
}
```

Step values are medians of the repeats.

## 5. Error handling

| Condition | Behaviour | Exit |
|---|---|---|
| Ollama unreachable on first call | message with `doctor` hint, no run row | 2 |
| Model not in Ollama | message suggesting `ollama pull MODEL`, no run row | 3 |
| Request fails mid-ramp | step row `error`, continue | 4 at end |
| All steps fail | run `failed` | 4 |
| `nvidia-smi` missing | warning, GPU fields null, `vram_full` rule skipped | 0 |
| `gguf-inspect` missing or fails | warning, no predictions | 0 |
| Ctrl+C | sampler stopped, run `interrupted` | 130 |
| DB newer than code | message, nothing written | 1 |

## 6. Testing strategy

All tests are offline. Fakes live in `conftest.py`.

| Test file | What it checks |
|---|---|
| `test_backend.py` | NDJSON stream via a fake transport, plus the real `http.client` transport against a local server: TTFT from fake clock, empty `response` chunks ignored, `error` line, invalid JSON line, stream without `done`, 404 → `ModelNotFound`, `/api/ps` parsing incl. missing `context_length` |
| `test_prompts.py` | filler is deterministic per seed, length within ±1 word of target, nonce differs per repeat, `target_tokens` math, `within` boundaries |
| `test_telemetry.py` | `parse_gpu_line` normal / `[N/A]` / garbage / wrong field count; `Sampler` with fake GPU + memory sources and a fake clock: sample count, phase labels, window peaks; stop is idempotent |
| `test_cliff_detector.py` | each rule alone; several rules on one step; no cliff → `safe_context` = max; baseline without decode → `speed_drop` skipped with note; failed steps ignored; all failed → both `null` |
| `test_storage.py` | schema created at `user_version` 1, newer version refused, foreign-key cascade, samples batch insert, parameterised queries with quotes in model names |
| `test_gguf.py` | `FROM` parsing (Linux path, Windows path, missing), binary search order, non-zero exit → error code, wrong `schema_version` |
| `test_profile_e2e.py` | full `profile` against a scripted fake Ollama: two contexts, second shows `size_vram < size` and a slower decode → cliff at the second context, rows in DB, JSON output valid, exit 0; one failing step → exit 4 and run `partial` |

Speed: no sleeping. Fake clocks advance time, and the sampler test drives ticks manually through a `tick()` method that the thread loop also calls.

## 7. Trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Ollama inside WSL2 (option A) | Windows Ollama | Only way RAM/swap data matches the process doing the work, without a Windows build |
| `argparse` | `typer` | Allowed by the rules, no extra dependency, three small sub-commands |
| Persistent `nvidia-smi -lms` | Spawn per sample; NVML Python bindings | Spawning is too slow at 250 ms; NVML adds a dependency and doesn't work the same way under WSL |
| Calibrate characters per token | Ship a tokenizer | No Ollama tokenize endpoint; a tokenizer would be a heavy dependency and model-specific |
| Warm-up request per step | Measure first request | Changing `num_ctx` reloads the model; without warm-up, TTFT would mostly measure disk loading |
| Median of 2 repeats | Mean of more repeats | Keeps a 16K run on a GTX 1650 reasonably short; `--repeats` raises it |
| JSON columns for nested data | Fully normalised tables | Never queried by field; easier to evolve |
| Separate `profiler.py` | Logic in `cli.py` | The whole run can be tested end-to-end without argparse |

## 8. Changes made during implementation

| Planned | Built | Why |
|---|---|---|
| `httpx` for HTTP | `http.client` behind a small `Transport` interface | No runtime dependency to install; the real transport is still tested against a local HTTP server |
| `psutil` for RAM/swap | `/proc/meminfo` | Same numbers on Linux/WSL2 (the only target), no dependency |
| One-point calibration | Two prompt sizes | Separates the chat template's fixed tokens from characters per token, so short prompts are sized accurately |
| Baseline sample before first request | Unload the model first (`keep_alive: 0`), wait 1 s, then sample | A model left loaded by an earlier chat would otherwise count as "baseline" |
| — | `sampler.tick()` at the start and end of every request | Every repeat has samples even when a request is shorter than the interval |

## 9. Learning notes

The author writes no code in this milestone. Concepts are explained in `docs/learn/milestone-2.md`.
