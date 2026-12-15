# Learning notes: Milestone 2 (the profiler)

These notes explain the ideas behind `llmlens profile` in plain language. Each section says where the idea lives in the code.

---

## 1. Two speeds: prefill and decode

When you send a prompt, the model works in two phases.

**Prefill** (Ollama calls it "prompt eval"): the model reads your whole prompt. All prompt tokens are processed together, as large matrix multiplications. The GPU's compute units are busy, so this phase is limited by **compute**. It's fast: hundreds or thousands of tokens per second.

**Decode**: the model writes its answer one token at a time. To produce each token, the GPU has to read **all the model's weights** plus the **whole KV cache** from memory, and it does very little math on each byte. So this phase is limited by **memory bandwidth** (how many bytes per second memory can deliver). It's slow: tens of tokens per second.

A rough rule: decode speed ≈ memory bandwidth ÷ bytes read per token. Your GTX 1650's VRAM delivers about 128–192 GB/s, depending on whether it has GDDR5 or GDDR6 memory. A 1.9 GB model can then read all its weights at most 65–100 times per second, and real speeds are lower than that limit.

*In the code:* `profiler.py` stores `prompt_tps` (prefill) and `decode_tps` (decode) separately. `stats.rate()` computes both from Ollama's counts and durations.

## 2. TTFT (time to first token)

TTFT is the wait between pressing Enter and seeing the first word. It includes the network, any queueing, and the whole prefill. Long prompts mean long TTFT, because prefill has to finish before the first output token.

*In the code:* `backend.py` starts a clock when it sends the request and stops it at the first streamed chunk that contains text. Empty chunks don't count.

## 3. Why speed collapses when memory spills out of VRAM

The GPU reads VRAM at about 128–192 GB/s. If part of the model or KV cache sits in normal RAM, the GPU has to fetch it over the PCIe bus (a few GB/s to ~16 GB/s), or the CPU has to compute those layers itself. Every token now waits for the slowest part. Moving even 10–20% of the work out of VRAM can make decode several times slower.

This is the **hardware cliff**. Speed stays flat as context grows, then drops sharply the moment memory no longer fits.

## 4. How llmlens finds the cliff: four rules

*In the code:* `cliff_detector.py`. It is a pure function: it gets numbers in and returns a verdict, with no I/O.

| Rule | Fires when | What it catches |
|---|---|---|
| `offload` | `/api/ps` reports `size_vram < size` | Ollama itself put part of the model in RAM when it loaded it |
| `vram_full` | VRAM use above 92% | The NVIDIA driver quietly spilling into shared RAM, which Ollama can't see |
| `speed_drop` | decode below 60% of the smallest context's speed | What you actually feel, whatever the cause |
| `swap_growth` | swap grew by more than 256 MiB | The whole computer running out of RAM and using the disk |

The first context length with any flag is the **cliff**. The last one before it is the **safe context**.

## 5. Why the context ramp and the warm-up

Ollama allocates the KV cache for the full `num_ctx` when it loads the model. Changing `num_ctx` makes it **reload** the model. If we measured that first request, TTFT would mostly be disk loading time. So each step starts with a small **warm-up** request that pays the load cost, and only then measures.

*In the code:* `Profiler._run_step()`.

## 6. Making the prompt the right size

To test "4096 tokens of context", the prompt must really be about 4,000 tokens. Ollama has no endpoint to count tokens, so llmlens measures it:

1. Send two prompts of different lengths and read back how many tokens Ollama counted.
2. Solve `tokens = template_tokens + characters / chars_per_token`. Two measurements give two equations, which is enough to find both unknowns: the fixed cost of the chat template and the characters per token.
3. Size every prompt from that. If a prompt still lands more than 10% off, scale it and measure once more.

Each prompt also starts with a unique line (a **nonce**). Ollama reuses work for a prompt start it has seen before (prompt caching), and the nonce makes sure every measured request does the full prefill.

*In the code:* `prompts.py` and `Profiler._calibrate()`.

## 7. `temperature: 0` and a fixed seed

Temperature controls randomness. At 0 the model always picks its most likely next token, and a fixed seed fixes any remaining random choices. The same prompt then gives the same output, so every quantization does the same amount of work and the speeds are comparable.

## 8. Measuring hardware while the model runs

The main program is blocked waiting for Ollama's stream while the model works, but that's exactly when VRAM peaks. So a **background thread** (`telemetry.Sampler`) wakes every 250 ms and records VRAM, GPU use, temperature, RAM and swap.

Two details:
- **One long-running `nvidia-smi`.** Starting `nvidia-smi` takes tens of milliseconds, more on WSL2. Instead llmlens starts it once with `--loop-ms=250`, and it prints a line every 250 ms. A reader thread keeps only the newest line.
- **Locks.** Two threads touch the same list of samples. A `threading.Lock` makes sure only one changes it at a time, so no sample is lost or half-written.

RAM comes from `/proc/meminfo`: used = `MemTotal - MemAvailable`. Linux uses spare RAM as a file cache, and `MemAvailable` counts that cache as free, so a big cache doesn't look like memory pressure.

## 9. Why Ollama runs inside WSL

Inside WSL2, `/proc/meminfo` describes the Ubuntu virtual machine, not Windows. If Ollama runs on Windows and spills into RAM, that happens in Windows memory, where llmlens can't see it. Running Ollama inside WSL puts the model and the measurements in the same system. (GPU numbers are fine either way, because `nvidia-smi` in WSL sees the whole GPU.)

## 10. Median of repeats

Each context is measured twice by default and the **median** is reported. One slow outlier (a browser tab, a thermal hiccup) shifts an average a lot but barely moves a median.

## 11. Storing results: SQLite and migrations

Every run goes into one file, `~/.llmlens/results.db`, with three tables: `runs` (one row per run), `profile_steps` (one row per measured request) and `samples` (the 250 ms telemetry).

- **Schema version.** SQLite keeps a number called `user_version` in the file header. llmlens stores its schema version there. When a later version of llmlens adds columns, it runs the new "migration" scripts in order. If the file comes from a *newer* llmlens, the old code refuses to touch it instead of corrupting it.
- **Placeholders.** Every SQL statement uses `?` for values. Gluing values into SQL text breaks on a model name containing a quote, and it's how SQL injection attacks work.

*In the code:* `storage.py`.

## 12. Testing without a GPU or Ollama

The tests run in under a second with no model, no GPU and no network. Every outside dependency (the HTTP connection, the clock, `nvidia-smi`, `/proc/meminfo`) is passed into the code as a parameter. Tests pass in fakes: a scripted Ollama that "slows down" at 4096 tokens, a clock that only moves when told to, and a GPU whose VRAM number the test sets. One test also starts a tiny real HTTP server, so the real network code is checked too.
