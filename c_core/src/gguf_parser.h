/*
 * gguf_parser.h - safe, bounds-checked reader for GGUF v2/v3 headers.
 *
 * Reads the header, metadata key-value pairs and the tensor-info table.
 * Never reads tensor data. Array contents are skipped (only element type and
 * count are kept), so even a 150k-entry tokenizer costs almost no memory.
 *
 * Validation follows llama.cpp's ggml/src/gguf.cpp, because a file that
 * llama.cpp rejects cannot be run by Ollama either.
 */
#ifndef LLMLENS_GGUF_PARSER_H
#define LLMLENS_GGUF_PARSER_H

#include <stddef.h>
#include <stdint.h>

#define GGUF_MAX_DIMS          4u
#define GGUF_MAX_ENTRIES       (1u << 20)  /* per table (KVs, tensors) */
#define GGUF_MAX_KEY_LEN       65535u      /* GGUF spec limit */
#define GGUF_MAX_STORED_STRING (1u << 20)  /* longer string values are skipped */
#define GGUF_MAX_TENSOR_NAME   64u         /* name length must be < 64 */
#define GGUF_DEFAULT_ALIGNMENT 32u

typedef enum {
    GGUF_TYPE_UINT8 = 0,
    GGUF_TYPE_INT8 = 1,
    GGUF_TYPE_UINT16 = 2,
    GGUF_TYPE_INT16 = 3,
    GGUF_TYPE_UINT32 = 4,
    GGUF_TYPE_INT32 = 5,
    GGUF_TYPE_FLOAT32 = 6,
    GGUF_TYPE_BOOL = 7,
    GGUF_TYPE_STRING = 8,
    GGUF_TYPE_ARRAY = 9,
    GGUF_TYPE_UINT64 = 10,
    GGUF_TYPE_INT64 = 11,
    GGUF_TYPE_FLOAT64 = 12,
    GGUF_TYPE_COUNT = 13
} gguf_value_type;

typedef struct {
    char *key; /* NUL-terminated; validated to contain no embedded NUL */
    gguf_value_type type;
    union {
        uint64_t u; /* UINT8..UINT64 and BOOL (0 or 1) */
        int64_t i;  /* INT8..INT64 */
        double f;   /* FLOAT32, FLOAT64 */
        struct {
            char *data;    /* NUL-terminated copy; NULL when omitted */
            uint64_t len;  /* length in the file (may contain NUL bytes) */
            int omitted;   /* 1 when len > GGUF_MAX_STORED_STRING */
        } str;
        struct {
            gguf_value_type elem_type;
            uint64_t count;
        } arr;
    } v;
} gguf_kv;

typedef struct {
    uint32_t n_dims;
    uint64_t dims[GGUF_MAX_DIMS]; /* unused dims are 1 */
    uint32_t ggml_type;
    uint64_t offset;     /* relative to gguf_file.data_offset */
    uint64_t n_elements;
    uint64_t n_bytes;
} gguf_tensor;

typedef struct {
    uint32_t version;
    uint64_t file_size;
    uint64_t kv_count;
    uint64_t tensor_count;
    gguf_kv *kvs;
    gguf_tensor *tensors;
    uint32_t alignment;
    uint64_t data_offset;   /* absolute offset where tensor data starts */
    uint64_t expected_size; /* data_offset + max(offset + n_bytes) */
} gguf_file;

typedef enum {
    GGUF_OK = 0,
    GGUF_ERR_IO,
    GGUF_ERR_BAD_MAGIC,
    GGUF_ERR_UNSUPPORTED_VERSION,
    GGUF_ERR_TRUNCATED,
    GGUF_ERR_CORRUPT,
    GGUF_ERR_LIMIT,
    GGUF_ERR_UNSUPPORTED_TENSOR_TYPE,
    GGUF_ERR_NOMEM
} gguf_status;

typedef struct {
    gguf_status status;
    int has_offset;     /* 0 for errors not tied to a file position */
    uint64_t offset;    /* byte offset where the problem was detected */
    char message[256];
} gguf_error;

/* On failure *out is left zeroed and nothing is leaked. */
gguf_status gguf_parse_file(const char *path, gguf_file *out, gguf_error *err);
gguf_status gguf_parse_buffer(const uint8_t *buf, size_t len, gguf_file *out,
                              gguf_error *err);
void gguf_free(gguf_file *gf); /* safe on a zeroed struct */

const gguf_kv *gguf_find(const gguf_file *gf, const char *key);
const char *gguf_value_type_name(gguf_value_type t);
const char *gguf_status_code(gguf_status s); /* "TRUNCATED", ... */

typedef struct {
    const char *name;
    uint32_t block_size; /* elements per block */
    uint32_t type_size;  /* bytes per block */
} ggml_type_info;

#define GGML_TYPE_COUNT_KNOWN 44u

/* NULL for unknown or removed types. */
const ggml_type_info *ggml_type_lookup(uint32_t type);
/* llama.cpp llama_ftype name (e.g. 15 -> "Q4_K_M"); NULL if unmapped. */
const char *gguf_ftype_name(uint32_t ftype);

#endif
