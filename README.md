# llmlens

Local LLM reality profiler: measures where local models hit hardware limits (VRAM spilling into RAM/swap) and how quantization damages structured output.

Status: Milestone 1 (`gguf-inspect`) and Milestone 2 (`llmlens profile`) are done. Milestones 3–4 (evals, reports) have not started.

## Setup (WSL2 Ubuntu)

```bash
sudo apt install -y build-essential python3-venv
curl -fsSL https://ollama.com/install.sh | sh      # Ollama inside WSL (quit Windows Ollama first)
ollama pull qwen2.5:3b-instruct-q4_K_M

git clone https://github.com/mrsintukr/Project-llmlens.git && cd Project-llmlens
make -C c_core                                     # builds gguf-inspect
python3 -m venv .venv && . .venv/bin/activate
pip install -e ".[dev]"
llmlens doctor                                     # checks Ollama, GPU, gguf-inspect, database
```

Why Ollama inside WSL: llmlens reads RAM and swap from inside WSL. If Ollama runs on Windows, its RAM use is invisible to llmlens. GPU numbers work either way.

## `llmlens profile`

Runs a model at increasing context lengths and measures time to first token, prefill speed and decode speed. Every 250 ms it records VRAM, GPU use, GPU temperature, RAM and swap. It reports the first context length where the model spills out of VRAM or slows down sharply.

```bash
llmlens profile qwen2.5:3b-instruct-q4_K_M                       # contexts 512..16384
llmlens profile qwen2.5:3b-instruct-q8_0 --contexts 512,2048,4096,8192
llmlens profile MODEL --json > run.json
```

Results are saved to `~/.llmlens/results.db` (SQLite). Exit codes: 0 ok, 1 usage, 2 Ollama unreachable, 3 model not found, 4 a step failed, 130 interrupted.

Tests: `pytest` (offline, under 1 s).

## `gguf-inspect` (C99)

Reads a GGUF v2/v3 header without loading tensor data. It prints JSON with the architecture, quantization, weight size, and theoretical FP16 KV-cache size at several context lengths.

```bash
cd c_core
make            # builds build/gguf-inspect
make test       # unit tests + CLI smoke test (offline, ~1 s)
make asan       # same tests under AddressSanitizer + UBSan

./build/gguf-inspect --ctx 512,2048,8192 --metadata model.gguf
llmlens inspect model.gguf                  # same, through the Python CLI
```

Exit codes: 0 ok, 1 usage, 2 I/O, 3 invalid/corrupt file, 4 unsupported GGUF feature, 5 out of memory. Errors are written as JSON on stderr.

## Docs

- Specs: [`.kiro/specs/`](.kiro/specs/) (requirements, design and tasks per milestone)
- Learning notes: [`docs/learn/`](docs/learn/)
