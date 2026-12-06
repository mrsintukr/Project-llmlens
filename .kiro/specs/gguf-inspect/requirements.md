# Requirements: Milestone 1 — `gguf-inspect` (C99)

## Introduction

`gguf-inspect` is a standalone C99 command-line tool in `c_core/`. It reads the header, metadata key-value pairs, and tensor-info table of a `.gguf` file (v2 or v3) without reading tensor weights. It reports the model architecture, quantization type, theoretical weight size, and theoretical FP16 KV-cache size at several context lengths, as JSON on stdout.

Milestone 2 (the Python profiler) will call this binary and parse its JSON, so the output format in `design.md` is a data contract.

**Target environment:** WSL2 Ubuntu on a Lenovo IdeaPad Gaming 3, `gcc -std=c99 -Wall -Wextra -Werror`. Inputs include Ollama blobs (`~/.ollama/models/blobs/sha256-*`, no file extension).

**Reference implementation:** llama.cpp `ggml/src/gguf.cpp` and `ggml/include/ggml.h` (checked December 2026, `GGML_TYPE_COUNT = 44`). Where the GGUF spec and llama.cpp differ, this tool follows llama.cpp, because a file llama.cpp rejects cannot be run in Ollama either.

## Glossary

- **KV pair:** one metadata entry (key string, value type, value).
- **Tensor info:** one entry in the tensor table (name, dimensions, ggml type, data offset).
- **Data section:** the aligned region after the tensor-info table that holds tensor weights. The tool never reads it.
- **ftype:** the `general.file_type` value (llama.cpp `llama_ftype`), e.g. `15` = `Q4_K_M`.

---

## Requirement 1: Header parsing

**User story:** As a developer, I want the tool to recognise valid GGUF files and reject everything else with a clear reason.

**Acceptance criteria**

1. WHEN the first 4 bytes are not `G G U F` THEN the tool SHALL exit with code 3 and error code `BAD_MAGIC`.
2. WHEN the version is 2 or 3 THEN the tool SHALL continue parsing.
3. WHEN the version is 1 THEN the tool SHALL exit with code 4 and error code `UNSUPPORTED_VERSION`, stating that GGUF v1 is not supported.
4. WHEN the version is 0 or greater than 3 THEN the tool SHALL exit with code 4 and `UNSUPPORTED_VERSION`.
5. WHEN the low 16 bits of the version are zero (e.g. `0x03000000`) THEN the tool SHALL report the file as big-endian and exit with code 4 and `UNSUPPORTED_VERSION`.
6. The tool SHALL decode all multi-byte integers and floats as little-endian, byte by byte, so the result does not depend on host byte order.
7. WHEN `tensor_count` or `metadata_kv_count` exceeds 1,048,576 THEN the tool SHALL exit with code 3 and `LIMIT_EXCEEDED` before allocating memory for entries.

## Requirement 2: Metadata parsing

**User story:** As a developer, I want every metadata type handled safely so that real model files parse and hostile files cannot crash the tool.

**Acceptance criteria**

1. The tool SHALL parse all 13 GGUF value types: `uint8`, `int8`, `uint16`, `int16`, `uint32`, `int32`, `float32`, `bool`, `string`, `array`, `uint64`, `int64`, `float64`.
2. WHEN a value type is outside 0–12 THEN the tool SHALL exit with code 3 and `CORRUPT`.
3. WHEN an array's element type is `array` (nested array) THEN the tool SHALL exit with code 3 and `CORRUPT`. (llama.cpp rejects these.)
4. The tool SHALL store scalar values and strings, and SHALL store only the element type and count for arrays. Array contents (e.g. 150k tokenizer strings) SHALL be skipped with bounds checks, not loaded.
5. WHEN a key is empty, contains a NUL byte, or is longer than 65,535 bytes THEN the tool SHALL exit with code 3 and `CORRUPT`.
6. WHEN two KV pairs have the same key THEN the tool SHALL exit with code 3 and `CORRUPT`.
7. WHEN `general.alignment` is present and is not a `uint32` power of two THEN the tool SHALL exit with code 3 and `CORRUPT`. WHEN it is absent THEN the tool SHALL use alignment 32.
8. A `bool` byte SHALL be read as true when non-zero (llama.cpp behaviour).
9. WHEN a string value is longer than 1 MiB THEN the tool SHALL skip its bytes (with bounds checks), keep its length, and mark it as omitted instead of storing it.

## Requirement 3: Tensor-info parsing

**User story:** As a developer, I want the theoretical weight size computed from the tensor table so I can compare it with measured VRAM later.

**Acceptance criteria**

1. The tool SHALL read each tensor's name, dimension count, dimensions, ggml type, and offset, without reading tensor data.
2. WHEN a tensor name contains a NUL byte or is 64 bytes or longer THEN the tool SHALL exit with code 3 and `CORRUPT`.
3. WHEN two tensors have the same name THEN the tool SHALL exit with code 3 and `CORRUPT`.
4. WHEN the dimension count exceeds 4 THEN the tool SHALL exit with code 3 and `CORRUPT`.
5. WHEN any dimension exceeds `INT64_MAX`, or the element count overflows `int64` THEN the tool SHALL exit with code 3 and `CORRUPT`.
6. WHEN the ggml type is 44 or higher, or is a removed type (4, 5, 31–33, 36–38) THEN the tool SHALL exit with code 4 and `UNSUPPORTED_TENSOR_TYPE`.
7. WHEN the first dimension is not a multiple of the type's block size THEN the tool SHALL exit with code 3 and `CORRUPT`.
8. The tool SHALL compute each tensor's byte size as `(n_elements / block_size) * type_size`, with overflow checks.
9. WHEN a tensor offset is not a multiple of the alignment, or `data_offset + offset + n_bytes` overflows THEN the tool SHALL exit with code 3 and `CORRUPT`.
10. The tool SHALL report total weight bytes, total parameter count, bits per weight, and a per-type breakdown (tensor count, parameters, bytes) sorted by bytes, largest first.

## Requirement 4: Truncation and file-size checks

**User story:** As a user, I want a partially downloaded model to be reported clearly instead of crashing the tool or giving wrong numbers.

**Acceptance criteria**

1. Before reading or allocating for any length-prefixed item (string, array, count), the tool SHALL check the length against the bytes remaining in the file.
2. WHEN the file ends before the header, metadata, or tensor-info table is complete THEN the tool SHALL exit with code 3 and `TRUNCATED`, reporting the byte offset where reading stopped.
3. The tool SHALL compute the expected file size as `data_offset + max(offset + n_bytes)` over all tensors.
4. WHEN the actual file size is smaller than the expected size (truncated data section) THEN the tool SHALL still exit 0, set `file.tensor_data_complete` to `false`, and add a warning.
5. The tool SHALL handle files larger than 4 GiB using 64-bit file offsets.

## Requirement 5: Model hyperparameter extraction

**User story:** As a developer, I want the architecture fields that drive memory use, regardless of model family.

**Acceptance criteria**

1. The tool SHALL read `general.architecture`, `general.name`, and `general.file_type`.
2. Using `arch = general.architecture`, the tool SHALL read `{arch}.block_count`, `{arch}.attention.head_count`, `{arch}.attention.head_count_kv`, `{arch}.embedding_length`, `{arch}.context_length`, `{arch}.attention.key_length`, and `{arch}.attention.value_length`.
3. Integer fields SHALL accept any GGUF integer type with a non-negative value. A field with a non-integer type SHALL be reported as `null` with a warning.
4. The tool SHALL map `general.file_type` to its llama.cpp name (e.g. `7` → `Q8_0`, `10` → `Q2_K`, `15` → `Q4_K_M`). An unmapped value SHALL be reported as `"unknown(N)"`.
5. WHEN `general.architecture` is missing (e.g. adapter or vocab-only file) THEN the tool SHALL exit 0 with model fields set to `null`, `kv_cache` set to `null`, and a warning.
6. A missing field SHALL be reported as `null`, never as 0.

## Requirement 6: Theoretical KV-cache and memory calculation

**User story:** As a developer, I want projected FP16 KV-cache size at several context lengths, so I can predict where a model will spill out of VRAM.

**Acceptance criteria**

1. The tool SHALL compute, matching llama.cpp's defaults:
   - `n_kv_heads = head_count_kv`, or `head_count` if absent (with a warning: no GQA assumed)
   - `head_dim_k = key_length`, or `n_embd / n_heads` if absent
   - `head_dim_v = value_length`, or `n_embd / n_heads` if absent
   - `kv_bytes_per_token = n_layers * n_kv_heads * (head_dim_k + head_dim_v) * 2`
   - `kv_bytes(ctx) = kv_bytes_per_token * ctx`
   When `head_dim_k == head_dim_v`, this equals the PLAN formula `2 * n_layers * n_kv_heads * head_dim * ctx * 2`.
2. By default the tool SHALL report context lengths 2048, 4096, 8192, 16384, and 32768.
3. WHEN `--ctx N[,N...]` is given THEN the tool SHALL use those context lengths instead (1–32 values, each 1 to 2^32).
4. For each context length the tool SHALL report KV bytes, KV MiB, weights + KV bytes, weights + KV MiB, and whether the length exceeds `{arch}.context_length` (`null` if that is unknown).
5. WHEN `n_heads` is 0 and a head dimension must be derived THEN the tool SHALL NOT divide, SHALL set `kv_cache` to `null`, and SHALL add a warning.
6. WHEN `n_embd` is not divisible by `n_heads` and a head dimension is derived THEN the tool SHALL add a warning.
7. WHEN any multiplication overflows `uint64` THEN the tool SHALL set `kv_cache` to `null` and add a warning.
8. WHEN `head_count` or `head_count_kv` is an array (per-layer values) THEN the tool SHALL set `kv_cache` to `null` with a warning that per-layer head counts are not supported in V1.
9. The tool SHALL add a warning (and still report the full-attention estimate) WHEN the model has:
   - `{arch}.attention.sliding_window` (sliding-window attention: estimate may be too high),
   - `{arch}.attention.kv_lora_rank` (multi-head latent attention: estimate is much too high),
   - any `{arch}.ssm.*` key (hybrid/state-space layers: estimate is too high).
10. WHEN `split.count` is greater than 1 THEN the tool SHALL warn that weight totals cover only this shard.

## Requirement 7: Output and CLI contract

**User story:** As the Milestone 2 Python profiler, I want stable, always-valid JSON and predictable exit codes.

**Acceptance criteria**

1. Usage: `gguf-inspect [--ctx LIST] [--metadata] [--help] [--version] <path>`.
2. On success the tool SHALL print one pretty-printed JSON object to stdout matching the schema in `design.md` (`schema_version: 1`) and exit 0.
3. WHEN `--metadata` is given THEN the output SHALL also include every KV pair (arrays as type and count only).
4. On failure the tool SHALL print nothing to stdout, print one JSON object `{"error": {"code", "message", "offset", "path"}}` to stderr, and exit with:

   | Exit | Meaning | Error codes |
   |---|---|---|
   | 0 | Success | — |
   | 1 | Bad command-line usage | `USAGE` |
   | 2 | Cannot open/read the file, or stdout write failed | `IO_ERROR` |
   | 3 | Invalid or corrupt file | `BAD_MAGIC`, `TRUNCATED`, `CORRUPT`, `LIMIT_EXCEEDED` |
   | 4 | Valid GGUF using an unsupported feature | `UNSUPPORTED_VERSION`, `UNSUPPORTED_TENSOR_TYPE` |
   | 5 | Out of memory | `OUT_OF_MEMORY` |

5. All strings from the file SHALL be JSON-escaped. Invalid UTF-8 SHALL be replaced with `\ufffd`, so output is always valid JSON.
6. Non-finite floats (NaN, Inf) SHALL be written as `null`.
7. `--ctx` values that are empty, zero, negative, non-numeric, or out of range SHALL produce exit 1 with `USAGE`.

## Requirement 8: Memory safety

**User story:** As the author, I want the parser to survive any input so the tool can be trusted on downloaded files.

**Acceptance criteria**

1. The tool SHALL NOT allocate memory based on an unvalidated length read from the file.
2. Entry arrays SHALL grow as entries are actually parsed, so memory use is proportional to bytes present in the file, not to declared counts.
3. Every exit path, success or error, SHALL free all heap allocations.
4. The test suite SHALL run clean under AddressSanitizer and UndefinedBehaviorSanitizer (`make asan`), and SHALL be runnable under valgrind (`make valgrind`) where it is installed.

## Requirement 9: Build and tests

**User story:** As the author, I want one command to build and verify everything offline in a few seconds.

**Acceptance criteria**

1. `c_core/Makefile` SHALL compile with `-std=c99 -Wall -Wextra -Werror -pedantic` and produce zero warnings under gcc on WSL2 Ubuntu.
2. `make` SHALL build `c_core/build/gguf-inspect`. `make test` SHALL build and run all tests. `make clean` SHALL remove `c_core/build/`.
3. Tests SHALL build synthetic GGUF byte buffers in memory, needing no real model and no network.
4. Tests SHALL cover: every value type, little-endian decoding, v2 and v3, every rejection rule in Requirements 1–3, every prefix length of a valid file (truncation sweep), oversized lengths and counts, a deterministic random byte-mutation run, KV math (including Qwen2.5-3B: 36,864 bytes/token), model-field defaults and warnings, JSON escaping, and the CLI exit codes.
5. `make test` SHALL finish in under 3 seconds.
6. Build outputs SHALL be git-ignored.

## Out of scope (Milestone 1)

- Reading tensor data or verifying checksums.
- Big-endian GGUF files and GGUF v1.
- KV-cache types other than FP16 (e.g. `q8_0` cache; planned for V2).
- Runtime overhead (compute buffers, CUDA context). This tool reports theoretical lower bounds only.
- Native Windows/MSVC builds. Code uses a small `_WIN32` shim for 64-bit file offsets, but only WSL2/Linux is tested.
