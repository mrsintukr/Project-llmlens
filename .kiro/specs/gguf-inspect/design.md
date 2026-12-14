# Design: Milestone 1 — `gguf-inspect` (C99)

Implements `requirements.md` in this folder. Requirement numbers are cited as `R<n>.<m>`.

## 1. Overview

```text
            argv
              |
              v
   +---------------------+      +-------------------+
   |       main.c        |----->|   json_writer.c   |---> stdout (report)
   | CLI, report layout, |      | escaping, UTF-8,  |---> stderr (error)
   | exit codes          |      | pretty printing   |
   +---------------------+      +-------------------+
        |           |
        v           v
+---------------+  +----------------+      +-----------+
| gguf_parser.c |->|  model_info.c  |----->| kv_math.c |
| bytes -> file |  | metadata ->    |      | pure,     |
| struct, type  |  | hyperparams +  |      | overflow- |
| tables        |  | warnings       |      | checked   |
+---------------+  +----------------+      +-----------+
```

Data flows one way: bytes → `gguf_file` → `model_info` → KV numbers → JSON. Only `gguf_parser.c` touches the input file. Only `main.c` writes to stdout/stderr.

### Change from the PLAN layout

PLAN lists `main.c`, `gguf_parser.{c,h}`, `kv_math.{c,h}`. I add two modules so that each piece can be unit-tested on its own:

- `model_info.{c,h}`: turns metadata into hyperparameters and warnings. Kept apart from `kv_math` so the math stays pure arithmetic with no parser dependency.
- `json_writer.{c,h}`: writes into a memory buffer, so tests can compare exact output strings and check escaping of hostile strings.

## 2. File layout

```text
c_core/
├── Makefile
├── src/
│   ├── main.c            # CLI parsing, report assembly, exit codes
│   ├── gguf_parser.c/.h  # reader, header/KV/tensor parsing, ggml type + ftype tables
│   ├── model_info.c/.h   # hyperparameter extraction, defaults, warnings
│   ├── kv_math.c/.h      # checked uint64 math, KV bytes, MiB conversion
│   └── json_writer.c/.h  # buffered pretty JSON writer, UTF-8 sanitising
└── tests/
    ├── harness.c/.h      # tiny test framework + GGUF byte-buffer builder
    ├── test_gguf_parser.c
    ├── test_kv_math.c    # kv_math + model_info
    ├── test_json_writer.c
    ├── run_tests.c       # main(); also `--write-fixtures DIR` for the CLI test
    └── cli_smoke.sh      # runs the real binary: exit codes, JSON validity
```

## 3. GGUF format summary (what the parser reads)

All values are little-endian.

```text
offset  size  field
0       4     magic "GGUF"
4       4     version (u32)           2 or 3
8       8     tensor_count (u64)
16      8     metadata_kv_count (u64)
24      ...   metadata_kv_count x KV pair
        ...   tensor_count x tensor info
        pad   zero padding up to a multiple of `alignment`
data_offset   tensor data (never read)

string     = u64 length, then `length` bytes (not NUL-terminated)
KV pair    = string key, u32 value_type, value
array      = u32 element_type, u64 count, count x element
tensor info= string name, u32 n_dims, n_dims x u64 dim, u32 ggml_type, u64 offset
```

`data_offset = align_up(end_of_tensor_infos, alignment)`, where `align_up(x, a) = (x + a - 1) & ~(a - 1)` and `a` is a power of two. Tensor `offset` is relative to `data_offset`.

Value type sizes: u8/i8/bool = 1, u16/i16 = 2, u32/i32/f32 = 4, u64/i64/f64 = 8. Strings and arrays are variable length.

## 4. Module designs

### 4.1 `gguf_parser` — reader

One reader struct with two backends, so tests (memory) and the CLI (file) share all parsing code:

```c
typedef struct {
    FILE          *fp;    /* file backend, or NULL */
    const uint8_t *mem;   /* memory backend, or NULL */
    uint64_t       size;  /* total bytes available */
    uint64_t       pos;   /* current offset; invariant: pos <= size */
} gguf_reader;
```

Primitives (all return `gguf_status`):

- `rd_bytes(r, dst, n)`: fails with `TRUNCATED` if `n > size - pos` (no underflow, since `pos <= size`). Otherwise `memcpy` or `fread`. A short `fread` is reported as `TRUNCATED`.
- `rd_skip(r, n)`: same bound check, then advances (`fseeko` for files). Skipping never moves past EOF, because the check happens first.
- `rd_u8/u16/u32/u64`: read raw bytes, then assemble: `v = b[0] | b[1] << 8 | ...`. This is correct on any host byte order. Comments in the code will explain little-endian.
- `rd_f32/f64`: read the integer bits, then `memcpy` into `float`/`double` (avoids strict-aliasing undefined behaviour). A file-scope check fails the build if `sizeof(float) != 4` or `sizeof(double) != 8`.

**File size and >4 GiB files (R4.5).** On Linux/WSL2, `gguf_parser.c` defines `_POSIX_C_SOURCE 200809L` and `_FILE_OFFSET_BITS 64` before any include, and uses `fseeko`/`ftello` with 64-bit `off_t`. Under `_WIN32` it uses `_fseeki64`/`_ftelli64` (untested, see out of scope). The size is taken once, at open.

**Why bounds-check before allocating (R8.1).** A length field is just 8 bytes the file author controls. A file can claim a 2^63-byte string. Comparing every length against `size - pos` before `malloc` or `fread` means the largest allocation is bounded by the real file size.

### 4.2 `gguf_parser` — data model

```c
#define GGUF_MAX_DIMS          4
#define GGUF_MAX_ENTRIES       (1u << 20)    /* R1.7, per table */
#define GGUF_MAX_KEY_LEN       65535u        /* R2.5 */
#define GGUF_MAX_STORED_STRING (1u << 20)    /* R2.9, 1 MiB */
#define GGUF_MAX_TENSOR_NAME   64u           /* R3.2, length must be < 64 */
#define GGUF_DEFAULT_ALIGNMENT 32u

typedef enum {
    GGUF_TYPE_UINT8 = 0, GGUF_TYPE_INT8, GGUF_TYPE_UINT16, GGUF_TYPE_INT16,
    GGUF_TYPE_UINT32, GGUF_TYPE_INT32, GGUF_TYPE_FLOAT32, GGUF_TYPE_BOOL,
    GGUF_TYPE_STRING, GGUF_TYPE_ARRAY, GGUF_TYPE_UINT64, GGUF_TYPE_INT64,
    GGUF_TYPE_FLOAT64, GGUF_TYPE_COUNT
} gguf_value_type;

typedef struct {
    char           *key;          /* NUL-terminated, no embedded NUL */
    gguf_value_type type;
    union {
        uint64_t u;               /* UINT8..UINT64, BOOL (0/1) */
        int64_t  i;               /* INT8..INT64 */
        double   f;               /* FLOAT32, FLOAT64 */
        struct { char *data; uint64_t len; int omitted; } str;  /* data NULL if omitted */
        struct { gguf_value_type elem_type; uint64_t count; } arr;
    } v;
} gguf_kv;

typedef struct {
    uint32_t n_dims;
    uint64_t dims[GGUF_MAX_DIMS];  /* unused dims = 1 */
    uint32_t ggml_type;
    uint64_t offset;               /* relative to data_offset */
    uint64_t n_elements;
    uint64_t n_bytes;
} gguf_tensor;                     /* names are checked, then freed (see 4.3) */

typedef struct {
    uint32_t     version;
    uint64_t     file_size;
    uint64_t     kv_count, tensor_count;
    gguf_kv     *kvs;
    gguf_tensor *tensors;
    uint32_t     alignment;
    uint64_t     data_offset;
    uint64_t     expected_size;    /* data_offset + max(offset + n_bytes) */
} gguf_file;

typedef enum {
    GGUF_OK = 0, GGUF_ERR_IO, GGUF_ERR_BAD_MAGIC, GGUF_ERR_UNSUPPORTED_VERSION,
    GGUF_ERR_TRUNCATED, GGUF_ERR_CORRUPT, GGUF_ERR_LIMIT,
    GGUF_ERR_UNSUPPORTED_TENSOR_TYPE, GGUF_ERR_NOMEM
} gguf_status;

typedef struct {
    gguf_status status;
    uint64_t    offset;        /* byte offset where the problem was found */
    char        message[256];  /* human-readable, built with snprintf */
} gguf_error;
```

Public API:

```c
gguf_status gguf_parse_file(const char *path, gguf_file *out, gguf_error *err);
gguf_status gguf_parse_buffer(const uint8_t *buf, size_t len, gguf_file *out, gguf_error *err);
void        gguf_free(gguf_file *gf);   /* safe on zeroed or partially filled structs */

const gguf_kv *gguf_find(const gguf_file *gf, const char *key);   /* linear scan */
const char    *gguf_value_type_name(gguf_value_type t);           /* "uint32", ... */

typedef struct { const char *name; uint32_t block_size; uint32_t type_size; } ggml_type_info;
const ggml_type_info *ggml_type_lookup(uint32_t type);  /* NULL if unknown or removed */
const char           *gguf_ftype_name(uint32_t ftype);  /* NULL if unmapped */
```

On any error, the parse functions free everything they allocated and leave `*out` zeroed.

### 4.3 `gguf_parser` — parse algorithm

1. **Header.** Read magic (`TRUNCATED` if under 4 bytes, `BAD_MAGIC` if wrong). Read version and apply R1.2–R1.5 in this order: `0`, low-16-bits-zero (big-endian), `1`, `> 3`. Read both counts. Check against `GGUF_MAX_ENTRIES`.
2. **KV pairs.** For each pair:
   - Read key length. Check `1 <= len <= 65535` and `len <= remaining`. Allocate `len + 1`, read, NUL-terminate. Reject embedded NUL with `memchr`.
   - Read value type. Reject `>= 13`.
   - Scalars: read and widen into `u`, `i`, or `f`.
   - String: read length, check against remaining. Store if `<= 1 MiB`, else skip and set `omitted`.
   - Array: read element type (reject `ARRAY` and `>= 13`) and count. For fixed-size elements, check `count * size` for overflow and against remaining, then skip in one step. For strings, first check `count * 8 <= remaining`, then for each element read its length, check it, and skip.
   - The `kvs` array starts at capacity `min(count, 64)` and doubles with `realloc` as needed (R8.2). Capacity math is overflow-checked.
3. **Duplicate keys.** Build a temporary array of key pointers, `qsort` with `strcmp`, compare neighbours. This is O(n log n), so a file with a million tiny keys cannot cause an O(n²) slowdown.
4. **Alignment.** Look up `general.alignment`. It must be `UINT32` and a power of two (`a != 0 && (a & (a - 1)) == 0`).
5. **Tensor infos.** For each tensor:
   - Read the name (bounds-checked; reject NUL bytes and length `>= 64`). Names are kept in a temporary list only to detect duplicates (same sort-and-compare as keys), then freed.
   - Read `n_dims` (`<= 4`) and dims (each `<= INT64_MAX`). Compute `n_elements` with checked multiply against `INT64_MAX`.
   - Read the type, look it up (R3.6), check `dims[0] % block_size == 0`.
   - `n_bytes = (n_elements / block_size) * type_size`, checked.
   - Read the offset. Check `offset % alignment == 0`.
6. **Data section.** `data_offset = align_up(pos, alignment)` (checked). For every tensor, compute `data_offset + offset + n_bytes` (checked) and keep the maximum as `expected_size`. With zero tensors, `expected_size = data_offset`.

Difference from llama.cpp: llama.cpp also requires tensors to be packed in order with no gaps. This tool only requires alignment, because it never reads the data, and the extra check would add nothing to the memory estimate.

### 4.4 ggml type table (R3.6–R3.8)

Taken from llama.cpp `ggml.c` `type_traits` and the `static_assert`s in `ggml-common.h` (December 2026).

| id | name | block | bytes | | id | name | block | bytes |
|---|---|---|---|---|---|---|---|---|
| 0 | F32 | 1 | 4 | | 22 | IQ2_S | 256 | 82 |
| 1 | F16 | 1 | 2 | | 23 | IQ4_XS | 256 | 136 |
| 2 | Q4_0 | 32 | 18 | | 24 | I8 | 1 | 1 |
| 3 | Q4_1 | 32 | 20 | | 25 | I16 | 1 | 2 |
| 6 | Q5_0 | 32 | 22 | | 26 | I32 | 1 | 4 |
| 7 | Q5_1 | 32 | 24 | | 27 | I64 | 1 | 8 |
| 8 | Q8_0 | 32 | 34 | | 28 | F64 | 1 | 8 |
| 9 | Q8_1 | 32 | 36 | | 29 | IQ1_M | 256 | 56 |
| 10 | Q2_K | 256 | 84 | | 30 | BF16 | 1 | 2 |
| 11 | Q3_K | 256 | 110 | | 34 | TQ1_0 | 256 | 54 |
| 12 | Q4_K | 256 | 144 | | 35 | TQ2_0 | 256 | 66 |
| 13 | Q5_K | 256 | 176 | | 39 | MXFP4 | 32 | 17 |
| 14 | Q6_K | 256 | 210 | | 40 | NVFP4 | 64 | 36 |
| 15 | Q8_K | 256 | 292 | | 41 | Q1_0 | 128 | 18 |
| 16 | IQ2_XXS | 256 | 66 | | 42 | Q2_0 | 64 | 18 |
| 17 | IQ2_XS | 256 | 74 | | 43 | F8_E4M3 | 1 | 1 |
| 18 | IQ3_XXS | 256 | 98 | | | | | |
| 19 | IQ1_S | 256 | 50 | | | | | |
| 20 | IQ4_NL | 32 | 18 | | | | | |
| 21 | IQ3_S | 256 | 110 | | | | | |

Removed (rejected): 4, 5, 31, 32, 33, 36, 37, 38. Anything `>= 44` is rejected as unsupported. Adding a future type means adding one table row.

Example: Q4_K stores 256 weights in 144 bytes, which is 4.5 bits per weight.

### 4.5 ftype names (R5.4)

From llama.cpp `llama.h` `enum llama_ftype`:

```text
0 F32      1 F16      2 Q4_0     3 Q4_1     7 Q8_0     8 Q5_0     9 Q5_1
10 Q2_K    11 Q3_K_S  12 Q3_K_M  13 Q3_K_L  14 Q4_K_S  15 Q4_K_M  16 Q5_K_S
17 Q5_K_M  18 Q6_K    19 IQ2_XXS 20 IQ2_XS  21 Q2_K_S  22 IQ3_XS  23 IQ3_XXS
24 IQ1_S   25 IQ4_NL  26 IQ3_S   27 IQ3_M   28 IQ2_S   29 IQ2_M   30 IQ4_XS
31 IQ1_M   32 BF16    36 TQ1_0   37 TQ2_0   38 MXFP4_MOE          39 NVFP4
40 Q1_0    41 Q2_0    42 F8_E4M3 1024 GUESSED
```

Note that ftype ids and ggml tensor type ids are different numbering schemes (ftype `7` = Q8_0, tensor type `8` = Q8_0). A "Q4_K_M" file is a mix of tensor types, mostly Q4_K with some Q6_K, which is why the output also has a per-type breakdown.

### 4.6 `model_info`

```c
typedef struct { int present; uint64_t value; } opt_u64;

typedef struct {
    const char *architecture;   /* borrowed from gguf_file; NULL if missing */
    const char *name;
    opt_u64 file_type;
    opt_u64 n_layers, n_heads, n_kv_heads, n_embd, max_ctx;
    opt_u64 head_dim_k, head_dim_v;      /* resolved values, after defaults */
    int      kv_computable;
    uint64_t kv_bytes_per_token;
} model_info;

#define MI_MAX_WARNINGS 16
typedef struct { int count; char msg[MI_MAX_WARNINGS][192]; } warning_list;

void model_info_extract(const gguf_file *gf, model_info *mi, warning_list *w);
```

- Keys are built with `snprintf("%s.attention.head_count", arch)`. If the result would not fit in the 256-byte buffer, the field is treated as missing.
- `get_uint(kv, &out)`: accepts any integer type. Signed values must be `>= 0`. Returns "wrong type" for floats, strings, and bools, and "array" for arrays (needed for R6.8).
- Defaults and checks follow R6.1 and R6.5–R6.10. `kv_computable` is false when any required input is missing, an array, zero where it is a divisor, or when the math overflows.
- Warnings for sliding window, MLA, SSM, and split files (R6.9, R6.10) are key-presence checks. The SSM check scans for keys starting with `{arch}.ssm.`.
- When the warning list is full, the last slot says "further warnings omitted".

### 4.7 `kv_math`

Pure functions, no I/O, every multiply and add checked:

```c
int  u64_mul(uint64_t a, uint64_t b, uint64_t *out);   /* 0 = ok, 1 = overflow */
int  u64_add(uint64_t a, uint64_t b, uint64_t *out);
int  kv_bytes_per_token(uint64_t n_layers, uint64_t n_kv_heads,
                        uint64_t head_dim_k, uint64_t head_dim_v,
                        uint64_t bytes_per_elem, uint64_t *out);
int  kv_cache_bytes(uint64_t bytes_per_token, uint64_t ctx, uint64_t *out);
double bytes_to_mib(uint64_t bytes);                   /* bytes / 1048576.0 */
```

`u64_mul` checks `a != 0 && b > UINT64_MAX / a`.

**Why the KV cache grows with context.** For every token in the context, each attention layer keeps one key vector and one value vector per KV head, so the next token can attend to it. Memory is therefore linear in context length, layer count, and KV-head count. Grouped-query attention (GQA) lets many query heads share a few KV heads. Qwen2.5-3B has 16 query heads but only 2 KV heads, which makes its cache 8x smaller than without GQA.

**Worked example (used as a test):** Qwen2.5-3B: 36 layers, 2 KV heads, head dim 128 (2048 / 16).
`36 * 2 * (128 + 128) * 2 = 36,864` bytes per token, so 72 MiB at 2K and 1,152 MiB at 32K.

### 4.8 `json_writer`

```c
typedef struct {
    char  *buf; size_t len, cap;
    int    depth;
    unsigned char has_items[32];   /* per nesting level: write a comma first? */
    int    after_key;              /* next value goes on the same line as its key */
    int    failed;                 /* out of memory or depth overflow; sticky */
} json_writer;

void jw_init(json_writer *w);   void jw_free(json_writer *w);
void jw_begin_object(json_writer *w);  void jw_end_object(json_writer *w);
void jw_begin_array(json_writer *w);   void jw_end_array(json_writer *w);
void jw_key(json_writer *w, const char *key);
void jw_string(json_writer *w, const char *s, size_t len);
void jw_uint(json_writer *w, uint64_t v);
void jw_int(json_writer *w, int64_t v);
void jw_double(json_writer *w, double v, int decimals);   /* non-finite -> null */
void jw_bool(json_writer *w, int v);
void jw_null(json_writer *w);
```

- Two-space indentation. Empty containers print as `{}` and `[]`.
- Escaping: `"` `\` `\n` `\r` `\t` `\b` `\f` get short escapes. Other bytes below `0x20`, and `0x7F`, become `\u00XX`.
- UTF-8: each sequence of 2–4 bytes is validated (no overlong forms, no surrogates `D800–DFFF`, nothing above `U+10FFFF`). Valid sequences are copied as-is. Each invalid byte becomes `\ufffd`.
- Integers are printed with `PRIu64`/`PRId64` from `<inttypes.h>`.

### 4.9 `main.c`

- Arguments: hand-written loop over `argv` (no `getopt`, which is POSIX-only). Exactly one path. `--ctx` values are parsed with `strtoull`, rejecting any token that does not start with a digit (because `strtoull("-1")` silently returns `UINT64_MAX`), plus `errno`/end-pointer checks.
- Flow: parse args → `gguf_parse_file` → `model_info_extract` → build report in a `json_writer` → `fwrite` to stdout → `fflush` and check `ferror` (exit 2 on write failure) → free everything.
- On error: write the error JSON to stderr and exit with the code from R7.4.

## 5. Output data contract (`schema_version: 1`)

This is the contract Milestone 2 depends on. Fields are only added in later versions, never renamed or removed, without bumping `schema_version`.

Example for Qwen2.5-3B-Instruct Q4_K_M (values illustrative):

```json
{
  "schema_version": 1,
  "tool": { "name": "gguf-inspect", "version": "0.1.0" },
  "file": {
    "path": "/home/me/.ollama/models/blobs/sha256-5ee4...",
    "size_bytes": 1929903264,
    "gguf_version": 3,
    "tensor_count": 434,
    "metadata_kv_count": 26,
    "alignment": 32,
    "tensor_data_offset": 5772288,
    "expected_size_bytes": 1929903264,
    "tensor_data_complete": true
  },
  "model": {
    "architecture": "qwen2",
    "name": "Qwen2.5 3B Instruct",
    "file_type": 15,
    "quantization": "Q4_K_M",
    "n_layers": 36,
    "n_heads": 16,
    "n_kv_heads": 2,
    "n_embd": 2048,
    "head_dim_k": 128,
    "head_dim_v": 128,
    "max_ctx": 32768
  },
  "weights": {
    "total_bytes": 1924130976,
    "total_mib": 1835.0,
    "n_params": 3085938688,
    "bits_per_weight": 4.988,
    "by_type": [
      { "type": "Q4_K", "tensors": 216, "n_params": 2600000000, "bytes": 1462500000 },
      { "type": "Q6_K", "tensors": 37,  "n_params": 480000000,  "bytes": 393750000 },
      { "type": "F32",  "tensors": 181, "n_params": 300000,     "bytes": 1200000 }
    ]
  },
  "kv_cache": {
    "dtype": "f16",
    "bytes_per_token": 36864,
    "contexts": [
      {
        "context_length": 2048,
        "kv_bytes": 75497472,
        "kv_mib": 72.0,
        "weights_plus_kv_bytes": 1999628448,
        "weights_plus_kv_mib": 1906.99,
        "exceeds_model_max": false
      }
    ]
  },
  "warnings": []
}
```

Field rules:

| Field | Type | Notes |
|---|---|---|
| `file.*` byte counts | integer | exact bytes |
| `file.tensor_data_complete` | bool | `size_bytes >= expected_size_bytes` |
| `model.*` | string / integer / `null` | `null` = missing or wrong type (R5.6) |
| `model.quantization` | string / `null` | ftype name, `"unknown(N)"`, or `null` if no `general.file_type` |
| `model.head_dim_k/v` | integer / `null` | resolved value after defaults |
| `weights.bits_per_weight` | number / `null` | `total_bytes * 8 / n_params`; `null` if `n_params == 0` |
| `weights.by_type` | array | sorted by `bytes`, largest first |
| `kv_cache` | object / `null` | `null` when not computable; a warning explains why |
| `*_mib` | number | 2 decimals, MiB = 1,048,576 bytes (same unit as `nvidia-smi`) |
| `exceeds_model_max` | bool / `null` | `null` if `max_ctx` unknown |
| `warnings` | array of strings | always present, may be empty |

With `--metadata`, one more top-level field (key order = file order):

```json
"metadata": {
  "general.architecture": { "type": "string", "value": "qwen2" },
  "qwen2.block_count":    { "type": "uint32", "value": 36 },
  "qwen2.rope.freq_base": { "type": "float32", "value": 1000000 },
  "tokenizer.ggml.tokens":{ "type": "array", "element_type": "string", "count": 151936 },
  "tokenizer.chat_template": { "type": "string", "value": null, "length": 2000000, "omitted": true }
}
```

Error output (stderr, stdout stays empty):

```json
{ "error": { "code": "TRUNCATED", "message": "string length 9223372036854775807 exceeds remaining 120 bytes", "offset": 4096, "path": "model.gguf" } }
```

`offset` is `null` for `USAGE` and file-open errors.

## 6. Error handling summary

| Condition | Status | Exit |
|---|---|---|
| Cannot open, stat, or read file | `GGUF_ERR_IO` | 2 |
| Wrong magic | `BAD_MAGIC` | 3 |
| EOF inside header / KV / tensor table | `TRUNCATED` | 3 |
| Invalid type, empty/NUL/duplicate key, bad alignment, bad tensor shape, misaligned offset, overflow | `CORRUPT` | 3 |
| Count above 1,048,576 | `LIMIT_EXCEEDED` | 3 |
| Version 0, 1, >3, or big-endian | `UNSUPPORTED_VERSION` | 4 |
| Unknown or removed ggml tensor type | `UNSUPPORTED_TENSOR_TYPE` | 4 |
| `malloc`/`realloc` returned NULL | `OUT_OF_MEMORY` | 5 |
| Data section shorter than expected | not an error: `tensor_data_complete: false` + warning | 0 |
| Missing hyperparameters / KV not computable | not an error: `null` fields + warning | 0 |

Cleanup uses a single `goto fail` label per function, which frees everything allocated so far. This is the usual C pattern for avoiding leaks on early returns.

## 7. Build design

```make
CC      = gcc
CFLAGS  = -std=c99 -Wall -Wextra -Werror -pedantic -O2
SAN     = -fsanitize=address,undefined -fno-omit-frame-pointer -g -O1
```

| Target | Action |
|---|---|
| `make` / `make all` | build `build/gguf-inspect` |
| `make test` | build and run `build/run_tests`, then `tests/cli_smoke.sh` |
| `make asan` | rebuild everything with `$(SAN)` into `build/asan/` and run the same tests |
| `make valgrind` | run `build/run_tests` under `valgrind --leak-check=full --error-exitcode=1` (skips with a message if valgrind is missing) |
| `make clean` | `rm -rf build` |

`make CC=clang` also works. A root `.gitignore` adds `c_core/build/`.

## 8. Testing strategy

All tests are offline and build GGUF files byte-by-byte in memory.

**Harness.** `CHECK(cond)` and `CHECK_EQ_U64(a, b)` macros record failures with file and line and keep going. `run_tests` prints a pass/fail summary and exits non-zero on any failure. The builder (`gbuf`) has `put_u8/u32/u64/f32/str`, `put_kv_*` helpers per value type, and `put_tensor`. `build_qwen2_fixture()` produces a file with Qwen2.5-3B hyperparameters and a few small real-typed tensors (F32, Q4_K, Q6_K), padded so the data section is complete.

**`test_gguf_parser.c`**

| Area | Cases |
|---|---|
| Valid files | empty (0 KV, 0 tensors); Qwen2-like fixture; v2 header; custom alignment 64 |
| Value types | all 12 scalar/string types with boundary values (e.g. `INT64_MIN`, `-1` as int8); byte-order check (`04 03 02 01` → `0x01020304`); `bool` byte `2` → true |
| Arrays | u8, string, empty array, string array with a lying count |
| Header rejects | bad magic; versions 0, 1, 4; big-endian `0x03000000`; counts above limit |
| KV rejects | type 13 and `0xFFFFFFFF`; nested array; empty key; key with NUL; key length 65,536; duplicate key; alignment 0, 3, or wrong type |
| Tensor rejects | 5 dims; dim > `INT64_MAX`; element-count overflow; removed type 4; type 44; `dims[0]` not a multiple of block size; misaligned offset; offset + size overflow; name length 64; duplicate name |
| Length abuse | string length `2^63` and `UINT64_MAX` → `TRUNCATED` without any large allocation (ASan aborts if one is attempted); huge array count does not loop or allocate |
| Truncation sweep | every prefix shorter than the end of the tensor-info table → `TRUNCATED` with an offset inside the prefix; every longer prefix (padding or data cut off) → `OK` with `tensor_data_complete` false until full size |
| Mutation fuzz | 20,000 runs with a fixed-seed PRNG flipping 1–8 random bytes of the fixture. Each must return some status without crashing. On `OK`, basic invariants are checked. Most useful under `make asan`. |
| File backend | write fixture to `build/`, parse by path, compare with buffer result; nonexistent path → `GGUF_ERR_IO` |
| Tables | spot checks: Q4_K = 256/144, Q8_0 = 32/34, NVFP4 = 64/36; ftype 15 = `Q4_K_M`; removed types → NULL |

**`test_kv_math.c`**

- `u64_mul`/`u64_add` at and beyond the overflow boundary.
- Qwen2.5-3B: 36,864 bytes/token; 2K = 75,497,472 bytes (72.00 MiB).
- Llama-3.2-3B: 28 layers, 8 KV heads, head dim 128: 114,688 bytes/token.
- Gemma-2-2B (`n_embd` 2304, 8 heads, `key_length` 256): uses 256, not 288; sliding-window warning appears.
- Missing `head_count_kv` → uses `n_heads` + warning.
- `n_heads = 0` → `kv_computable = 0`, warning, no division.
- `n_embd` not divisible by `n_heads` → warning.
- Array-valued `head_count_kv` → not computable + warning.
- MLA, SSM, and split warnings; missing architecture; wrong-type field → `null`.

**`test_json_writer.c`**

- Exact pretty-print output for a nested object/array, including empty containers.
- Escaping of quotes, backslash, all control bytes, `0x7F`.
- Valid 2/3/4-byte UTF-8 copied unchanged.
- Invalid input → `\ufffd`: lone continuation byte, overlong `C0 AF`, surrogate `ED A0 80`, `F5`, truncated sequence at end of string.
- NaN and Inf → `null`.

**`cli_smoke.sh`** (runs the real binary on fixtures written by `run_tests --write-fixtures build/fixtures`)

- Valid fixture → exit 0, stdout parses with `python3 -m json.tool` (skipped with a message if Python is missing), contains `"bytes_per_token": 36864`.
- `--ctx 512,1024` → output contains context length 512. `--metadata` → output contains a `metadata` object.
- Truncated fixture → exit 3, stderr contains `TRUNCATED`, stdout empty.
- Missing file → exit 2. No arguments → exit 1. `--ctx 0`, `--ctx -5`, `--ctx abc`, `--ctx ""` → exit 1.

**Timing target:** whole suite under 1 second normally, under 3 seconds with sanitizers.

**Manual check after build (your laptop, R-exit criteria):** run `./build/gguf-inspect` on the largest blob in `~/.ollama/models/blobs/` for `qwen2.5:3b-instruct-q4_K_M` and confirm `qwen2`, `Q4_K_M`, 36 layers, 2 KV heads, 36,864 bytes/token. The sandbox I work in has no network access to model downloads, so this real-file check has to happen on your machine.

## 9. Design decisions and trade-offs

| Decision | Alternative | Why |
|---|---|---|
| Follow llama.cpp's validation (reject nested arrays, empty keys, duplicate names) | Follow the GGUF spec text only | A file llama.cpp rejects can't run in Ollama, so reporting it as valid would mislead. |
| Reject unknown tensor types (exit 4) | Skip them and report partial totals | Partial weight totals would quietly produce a wrong memory estimate. A clear error plus a one-line table fix is safer. |
| Truncated data section is a warning, not an error | Fail on any truncation | The tool never reads tensor data, and the memory estimate is still correct. The flag lets the profiler refuse broken files itself. |
| Memory reader + file reader sharing one parser | Tests write temp files; or `fmemopen` | Fast in-memory truncation and fuzz tests, while the real file path is still tested. `fmemopen` isn't available on MinGW. |
| Don't store array contents | Store small arrays | Nothing in Milestones 1–4 needs them. Per-layer head counts are flagged instead (R6.8). |
| Full-attention KV formula + warnings for SWA/MLA/SSM | Per-architecture formulas | Keeps V1 simple and correct for the target models (Qwen2.5, Llama 3.2), without silently wrong numbers for the others. |
| JSON built in memory, then written | Stream to stdout | Lets tests compare exact strings, and on error stdout stays empty. Output size is small (KBs). |
| Added `model_info` and `json_writer` modules | Keep everything in `main.c` | Each can be unit-tested without spawning the binary. |
