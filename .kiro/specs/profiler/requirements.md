# Requirements: Milestone 2 — `llmlens profile` (hardware & context-ramp profiler)

## Introduction

`llmlens profile <model>` runs a local Ollama model at increasing context lengths. For each length it measures time to first token (TTFT), prompt-processing speed and generation speed. A background thread samples GPU memory, GPU utilisation, GPU temperature, RAM and swap every 250 ms. A cliff detector reports the first context length where the model spills out of VRAM or slows down sharply. Everything is saved to SQLite so Milestone 4 can compare runs.

When the model's GGUF file is available, the profiler also runs `gguf-inspect` (Milestone 1) and stores its predicted memory next to the measured memory.

**Target environment:** WSL2 Ubuntu, Python 3.11+, NVIDIA GeForce GTX 1650 (4 GB VRAM), Ollama.

**Reference:** Ollama REST API (`docs/api.md` and `api/types.go` in `ollama/ollama`, checked December 2026): `/api/generate`, `/api/ps` (`size`, `size_vram`, `context_length`), `/api/show` (`modelfile`, `model_info`), `/api/version`.

## Glossary

- **Context length:** the `num_ctx` Ollama allocates for a request. KV-cache memory grows linearly with it.
- **Prefill / prompt eval:** processing all prompt tokens at once. Mostly limited by GPU compute.
- **Decode:** generating output tokens one at a time. Mostly limited by memory bandwidth, so it slows sharply when weights or KV cache sit in system RAM.
- **TTFT:** wall-clock time from sending the request to receiving the first generated token.
- **Offload / spillover:** Ollama placing part of the model in system RAM instead of VRAM (`size_vram < size` in `/api/ps`).
- **Step:** one context length in the ramp. **Repeat:** one measured request at that step.

---

## Requirement 1: Command line

**User story:** As a developer, I want one command that profiles a model across context lengths.

**Acceptance criteria**

1. `llmlens profile MODEL` SHALL accept:
   - `--contexts LIST` (default `512,2048,4096,8192,16384`; 1–16 values, each 256 to 1,048,576, sorted ascending and de-duplicated before running)
   - `--host URL` (default: `$OLLAMA_HOST`, else `http://127.0.0.1:11434`)
   - `--repeats N` (default 2, range 1–10)
   - `--num-predict N` (tokens to generate per request; default 128, range 16–2048)
   - `--interval-ms N` (telemetry interval; default 250, range 50–5000)
   - `--timeout S` (per request; default 600 seconds)
   - `--gguf PATH` / `--no-gguf` (see Requirement 6)
   - `--db PATH` (default: `$LLMLENS_DB`, else `~/.llmlens/results.db`)
   - `--json` (print the run summary as JSON instead of a table)
2. `llmlens inspect PATH [--ctx LIST]` SHALL run `gguf-inspect` and print its JSON unchanged.
3. `llmlens doctor [--host URL]` SHALL check and report: Ollama reachable and its version, `nvidia-smi` available and the GPU it reports, `gguf-inspect` found, database writable, and whether the process runs under WSL. Each check prints OK, WARN or FAIL with a one-line fix hint.
4. Invalid arguments SHALL exit with code 1 and a one-line message.
5. Exit codes: 0 all steps measured; 1 usage error; 2 Ollama unreachable; 3 model not found in Ollama; 4 run finished but at least one step failed; 130 interrupted with Ctrl+C.

## Requirement 2: Hardware fingerprint

**User story:** As a reader of results, I want to know exactly what machine produced them.

**Acceptance criteria**

1. Before profiling, the tool SHALL record: OS name and kernel version, whether it runs under WSL (from `/proc/version` containing `microsoft`), CPU model, physical and logical core counts, total RAM, total swap, Python version, and llmlens version.
2. WHEN `nvidia-smi` is available THEN the tool SHALL record GPU name, total VRAM (MiB), and driver version, for GPU index 0.
3. WHEN `nvidia-smi` is missing or fails THEN the tool SHALL record `gpu: null`, warn once, and continue in CPU-only mode.
4. The tool SHALL record the Ollama version (`/api/version`) and the model's quantization and parameter size (`/api/show` `details`).

## Requirement 3: Prompt construction

**User story:** As a developer, I want each step to really fill the context to the requested length, so the measurement matches the label.

**Acceptance criteria**

1. For a step with context length `C`, the tool SHALL target a prompt of `C - num_predict - 64` tokens. The 64-token margin covers the chat template.
2. Filler text SHALL be built deterministically from a fixed built-in word list and a seed, so two runs with the same settings send identical filler.
3. Because Ollama has no tokenizer endpoint, the tool SHALL calibrate once per run: send two prompts of different lengths (about 600 and 3,000 characters of filler), read `prompt_eval_count` for each, and solve `tokens = template_tokens + chars / chars_per_token`. Prompts are then sized from that. If calibration fails, it SHALL assume 4 characters per token and warn.
4. WHEN the measured `prompt_eval_count` differs from the target by more than 10% THEN the tool SHALL resize the prompt once using the measured ratio and retry. If it still differs by more than 10%, it SHALL keep the result and store a warning.
5. Each prompt SHALL start with a unique nonce (run id, step, repeat) so Ollama's prompt cache cannot reuse earlier work. WHEN `prompt_eval_cached_count` is above 0 THEN the tool SHALL store a warning for that repeat.
6. The prompt SHALL end with an instruction to keep writing, so the model is likely to generate the full `num_predict` tokens. WHEN `eval_count` is below 32 THEN the decode speed for that repeat SHALL be flagged as low-confidence.

## Requirement 4: Measurement

**User story:** As a developer, I want separate prefill and decode numbers, because they fail for different hardware reasons.

**Acceptance criteria**

1. Every request SHALL use `/api/generate` with `stream: true` and options `num_ctx = C`, `num_predict`, `temperature: 0`, `seed: 42`.
2. Before the measured repeats of each step, the tool SHALL send one warm-up request with the same `num_ctx` and a short prompt. Changing `num_ctx` makes Ollama reload the model, and the warm-up keeps that load time out of the measurements.
3. For each measured repeat, the tool SHALL record:
   - `ttft_ms`: wall clock from sending the request to the first chunk with a non-empty `response`
   - `prompt_tokens` = `prompt_eval_count`, `cached_tokens` = `prompt_eval_cached_count` (0 if absent)
   - `prompt_tps` = `prompt_eval_count / prompt_eval_duration` (durations are nanoseconds)
   - `decode_tps` = `eval_count / eval_duration`
   - `wall_decode_tps` = `(eval_count - 1) / (time of last token - time of first token)`, as a cross-check
   - `load_ms`, `total_ms`, `done_reason`
4. A speed SHALL be stored as `null` (never 0 and never infinity) when its token count or duration is 0 or missing.
5. Right after each measured repeat, the tool SHALL call `/api/ps` and record the model's `size`, `size_vram` and `context_length`.
6. WHEN `/api/ps` reports a `context_length` different from the requested `C` THEN the tool SHALL store a warning (Ollama may cap it).
7. The step result SHALL use the median of the repeats for every speed and time.
8. WHEN a request fails (HTTP error, timeout, broken stream, error object in the stream) THEN the tool SHALL store the error for that step, skip the step's remaining repeats, and continue with the next step.
9. WHEN `C` exceeds the model's maximum context (from `gguf-inspect` `max_ctx` or `/api/show` `model_info["<arch>.context_length"]`) THEN the step SHALL be skipped with a warning.
10. A malformed streaming line SHALL be reported as a step error, never as a crash.

## Requirement 5: Telemetry

**User story:** As a developer, I want to see memory and temperature over time, so I can see the moment VRAM fills up.

**Acceptance criteria**

1. A background thread SHALL sample every `--interval-ms` from the start of the warm-up of the first step until the end of the last step.
2. Each sample SHALL contain: monotonic time (ms since run start), step context length, phase (`warmup`, `prefill`, `decode`, `idle`), VRAM used and total (MiB), GPU utilisation (%), GPU temperature (°C), RAM used (MiB), swap used (MiB).
3. GPU values SHALL come from one long-running `nvidia-smi --query-gpu=memory.used,memory.total,utilization.gpu,temperature.gpu --format=csv,noheader,nounits -lms <interval>` process, not one process per sample. (Starting `nvidia-smi` costs tens of milliseconds, which is too slow at 250 ms on WSL2.)
4. Values reported as `[N/A]`, empty, or unparseable SHALL be stored as `null`.
5. WHEN `nvidia-smi` is unavailable or exits during the run THEN GPU fields SHALL be `null` and RAM/swap sampling SHALL continue.
6. RAM and swap SHALL come from `/proc/meminfo` (RAM used = `MemTotal - MemAvailable`, swap used = `SwapTotal - SwapFree`; the same definitions `psutil` and `free` use).
7. The tool SHALL ask Ollama to unload the model (`keep_alive: 0`), wait one second, and record a baseline sample before the first request: VRAM, RAM and swap in use before the model is loaded.
8. Per measured repeat, the tool SHALL compute peak VRAM, peak RAM, peak swap, peak GPU temperature and mean GPU utilisation over the samples taken during that repeat.
9. The sampler SHALL stop and join cleanly on success, on error, and on Ctrl+C, leaving no `nvidia-smi` process running.

## Requirement 6: Theoretical memory from `gguf-inspect`

**User story:** As a developer, I want predicted and measured memory side by side.

**Acceptance criteria**

1. WHEN `--gguf PATH` is given THEN the tool SHALL run `gguf-inspect --ctx <contexts> PATH`.
2. WHEN neither `--gguf` nor `--no-gguf` is given THEN the tool SHALL take the `FROM` path from `/api/show` `modelfile` and use it if that file exists locally. (This works when Ollama runs in the same OS as llmlens.)
3. The binary SHALL be found in this order: `$LLMLENS_GGUF_INSPECT`, `c_core/build/gguf-inspect` in the source tree, then `gguf-inspect` on `PATH`.
4. The full `gguf-inspect` JSON SHALL be stored with the run, and each step SHALL store `predicted_weights_plus_kv_mib` from it.
5. WHEN the binary or file is missing, or `gguf-inspect` exits non-zero, THEN the tool SHALL warn and continue without predictions.
6. The tool SHALL accept `gguf-inspect` output with `schema_version` 1 and SHALL warn and ignore any other version.

## Requirement 7: Cliff detection

**User story:** As a developer, I want the tool to tell me where the model breaks on my machine and why.

**Acceptance criteria**

1. The detector SHALL be a pure function: a list of step summaries plus hardware info in, a result out. No I/O.
2. A step SHALL be flagged when any of these is true:
   - **offload:** `size_vram < size` from `/api/ps` (Ollama put part of the model in system RAM)
   - **vram_full:** peak VRAM > 92% of total VRAM
   - **swap_growth:** peak swap minus baseline swap > 256 MiB
   - **speed_drop:** `decode_tps` < 60% of the baseline step's `decode_tps` (a drop of more than 40%)
3. The baseline step SHALL be the smallest successful step. WHEN it has no `decode_tps` THEN `speed_drop` SHALL be skipped and noted.
4. The result SHALL include: the first flagged context length (or `null`), the reasons for every flagged step, each step's decode-speed ratio to the baseline, and the last context length with no flag ("safe context").
5. Thresholds SHALL be named constants, stored with every run so results stay interpretable if defaults change later.
6. Failed and skipped steps SHALL not be flagged, and SHALL not count as safe.

## Requirement 8: Storage

**User story:** As a developer, I want every run saved so I can compare quantizations later.

**Acceptance criteria**

1. Results SHALL be stored in SQLite at the path from Requirement 1. The parent folder SHALL be created if missing.
2. The database SHALL store: runs (with hardware, settings, thresholds, gguf JSON, cliff result, status, start and end times), step results (one row per measured repeat, plus step-level errors and warnings), and telemetry samples.
3. The schema version SHALL be kept in `PRAGMA user_version`. Opening a database with a newer version SHALL fail with a clear message. Opening an older version SHALL apply migrations in order inside a transaction.
4. All SQL SHALL use parameter placeholders (no string formatting of values).
5. A run row SHALL be created with status `running` before the first request, and updated to `completed`, `partial` (some steps failed), `failed`, or `interrupted`.
6. Samples SHALL be written in batches (at most once per second), not one transaction per sample.

## Requirement 9: Output

**User story:** As a developer, I want a readable summary right after the run.

**Acceptance criteria**

1. By default the tool SHALL print progress lines during the run (step, repeat, tokens, speeds) to stderr, and a final summary table to stdout. Columns: context, prompt tokens, TTFT ms, prefill tok/s, decode tok/s, % of baseline, VRAM peak / total MiB, `size_vram / size`, predicted MiB, flags.
2. After the table it SHALL print the cliff result in one or two plain sentences, the run id, and the database path.
3. With `--json` the summary SHALL be one JSON object on stdout (format in `design.md`), and progress SHALL still go to stderr.
4. Warnings SHALL be printed after the summary and stored in the database.

## Requirement 10: Tests and packaging

**User story:** As the author, I want fast offline tests and a simple install.

**Acceptance criteria**

1. The project SHALL use `pyproject.toml` with no runtime dependencies (HTTP via `http.client`, memory via `/proc/meminfo`, CLI via `argparse`) and dev dependency `pytest`.
2. `pip install -e ".[dev]"` SHALL install a `llmlens` command.
3. `pytest` SHALL run fully offline in under 3 seconds, with no Ollama, no GPU, and no `nvidia-smi`.
4. Tests SHALL cover: stream parsing (normal, error object, malformed line, empty response chunks), speed math including zero/missing durations, prompt sizing and calibration, `nvidia-smi` line parsing including `[N/A]`, the sampler with a fake GPU source, the cliff detector for each rule and the "no cliff" and "all failed" cases, SQLite schema creation, migration refusal for newer versions, the real HTTP transport against a local test server, and a full `profile` run against a scripted fake Ollama with a fake GPU.
5. Each module SHALL take its external dependencies (HTTP transport, subprocess runner, clock, memory reader) as parameters with real defaults, so tests can replace them.

## Out of scope (Milestone 2)

- `llama-server` / OpenAI-compatible backends (planned; the backend module is shaped so one can be added).
- KV-cache quantisation sweeps and `--n-gpu-layers` control (V2).
- Windows-native Python, AMD and Apple GPUs.
- Measuring Windows host RAM from inside WSL (see design section 2).
- Charts and comparisons between runs (Milestone 4).
