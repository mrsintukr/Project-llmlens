# Tasks: Milestone 1 — `gguf-inspect`

- [x] 1. Build scaffolding
  - `c_core/Makefile` with `all`, `test`, `asan`, `valgrind`, `clean`; root `.gitignore`
  - _Requirements: 9.1, 9.2, 9.6_
- [x] 2. `kv_math` module: checked `u64_mul`/`u64_add`, KV bytes per token, KV bytes at context, MiB conversion
  - _Requirements: 6.1, 6.7_
- [x] 3. `json_writer` module: buffered pretty printer, escaping, UTF-8 validation, non-finite → null
  - _Requirements: 7.5, 7.6_
- [x] 4. `gguf_parser` module
  - [x] 4.1 Reader with memory and file backends, 64-bit offsets, little-endian decoding
    - _Requirements: 1.6, 4.1, 4.5, 8.1_
  - [x] 4.2 Header parsing and version/limit rules
    - _Requirements: 1.1–1.7_
  - [x] 4.3 KV parsing: all value types, arrays skipped, key rules, duplicates, alignment
    - _Requirements: 2.1–2.9, 8.2_
  - [x] 4.4 Tensor-info parsing, ggml type table, size math, data offset, expected size
    - _Requirements: 3.1–3.10, 4.2–4.4_
  - [x] 4.5 ftype name table, `gguf_find`, `gguf_free`
    - _Requirements: 5.4, 8.3_
- [x] 5. `model_info` module: hyperparameter extraction, defaults, warnings
  - _Requirements: 5.1–5.6, 6.1, 6.5–6.10_
- [x] 6. `main.c`: argument parsing, report assembly, error JSON, exit codes
  - _Requirements: 6.2–6.4, 7.1–7.7_
- [x] 7. Tests
  - [x] 7.1 Harness and GGUF byte builder, fixtures
  - [x] 7.2 Parser tests (valid, rejects, length abuse, truncation sweep, mutation fuzz, file backend, tables)
  - [x] 7.3 `kv_math` + `model_info` tests
  - [x] 7.4 `json_writer` tests
  - [x] 7.5 `cli_smoke.sh`
  - _Requirements: 9.3–9.5_
- [x] 8. Verify: `make test` with zero warnings (gcc and clang), `make asan` clean, timing under 3 s
  - _Requirements: 8.4, 9.1, 9.5_
- [x] 9. Manual: run on a real Ollama blob on the author's laptop
  - Verified on GTX 1650 4 GB, WSL2 Ubuntu, `qwen2.5:3b-instruct-q4_K_M`
    (blob `sha256-5ee4f07c...`, 1,929,903,008 bytes): `qwen2`, `Q4_K_M`,
    36 layers, 16 heads, 2 KV heads, 36,864 bytes/token, 3,085,938,688 params,
    4.988 bits/weight, `tensor_data_complete: true`, no warnings.
    `tensor_data_offset + weights.total_bytes` equals the file size exactly.
