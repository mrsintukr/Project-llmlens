# llmlens

Local LLM reality profiler: measures where local models hit hardware limits (VRAM spilling into RAM/swap) and how quantization damages structured output.

Status: Milestone 1 (`gguf-inspect`) is done. Milestones 2–4 (profiler, evals, reports) have not started.

## `gguf-inspect` (C99)

Reads a GGUF v2/v3 header without loading tensor data. It prints JSON with the architecture, quantization, weight size, and theoretical FP16 KV-cache size at several context lengths.

```bash
cd c_core
make            # builds build/gguf-inspect
make test       # unit tests + CLI smoke test (offline, ~1 s)
make asan       # same tests under AddressSanitizer + UBSan

# Ollama blobs have no extension; the largest sha256-* file is the model.
./build/gguf-inspect ~/.ollama/models/blobs/sha256-<hash>
./build/gguf-inspect --ctx 512,2048,8192 --metadata model.gguf
```

Exit codes: 0 ok, 1 usage, 2 I/O, 3 invalid/corrupt file, 4 unsupported GGUF feature, 5 out of memory. Errors are written as JSON on stderr.

Spec: [`.kiro/specs/gguf-inspect/`](.kiro/specs/gguf-inspect/). The output schema (section 5 of `design.md`) is the contract the Python profiler will use.
