/*
 * gguf_parser.c - see gguf_parser.h.
 *
 * Safety model: the file is hostile until proven otherwise.
 *   1. Every length or count read from the file is compared with the bytes
 *      that actually remain BEFORE anything is allocated or read. A file can
 *      claim a 2^63-byte string; the largest allocation we ever make is
 *      bounded by the real file size.
 *   2. Arrays of entries grow as entries are parsed, so memory use follows
 *      the bytes present, not the counts the header declares.
 *   3. All size arithmetic goes through the checked helpers in kv_math.c.
 *   4. Every allocation is reachable from the gguf_file (or a local that is
 *      freed on the single `fail:` path), so errors never leak.
 */

/* Must come before any #include: exposes fseeko/ftello with a 64-bit off_t,
 * so files larger than 2 GiB (most 3B+ models) work on Linux / WSL2. */
#if !defined(_WIN32)
#define _POSIX_C_SOURCE 200809L
#define _FILE_OFFSET_BITS 64
#endif

#include "gguf_parser.h"
#include "kv_math.h"

#include <errno.h>
#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#if defined(_WIN32)
/* Untested: MSVCRT's 64-bit seek/tell (plain ftell is 32-bit on Windows). */
typedef __int64 file_off;
#define FSEEK64 _fseeki64
#define FTELL64 _ftelli64
#else
#include <sys/types.h>
typedef off_t file_off;
#define FSEEK64 fseeko
#define FTELL64 ftello
#endif

/* C99 has no _Static_assert; a negative array size fails the build instead.
 * We reinterpret raw bits as IEEE-754 floats, so the sizes must match. */
typedef char assert_float_is_32_bits[(sizeof(float) == 4) ? 1 : -1];
typedef char assert_double_is_64_bits[(sizeof(double) == 8) ? 1 : -1];

#if defined(__GNUC__)
#define PRINTF_LIKE(f, a) __attribute__((format(printf, f, a)))
#else
#define PRINTF_LIKE(f, a)
#endif

/* ------------------------------------------------------------------ */
/* Type tables                                                         */
/* ------------------------------------------------------------------ */

/* ggml tensor types: name, elements per block, bytes per block.
 * Source: llama.cpp ggml.c type_traits + ggml-common.h static_asserts
 * (Dec 2026). Removed ids (4, 5, 31-33, 36-38) have a NULL name.
 * Example: Q4_K packs 256 weights into 144 bytes = 4.5 bits/weight. */
static const ggml_type_info GGML_TYPES[GGML_TYPE_COUNT_KNOWN] = {
    /*  0 */ {"F32", 1, 4},       /*  1 */ {"F16", 1, 2},
    /*  2 */ {"Q4_0", 32, 18},    /*  3 */ {"Q4_1", 32, 20},
    /*  4 */ {NULL, 0, 0},        /*  5 */ {NULL, 0, 0},
    /*  6 */ {"Q5_0", 32, 22},    /*  7 */ {"Q5_1", 32, 24},
    /*  8 */ {"Q8_0", 32, 34},    /*  9 */ {"Q8_1", 32, 36},
    /* 10 */ {"Q2_K", 256, 84},   /* 11 */ {"Q3_K", 256, 110},
    /* 12 */ {"Q4_K", 256, 144},  /* 13 */ {"Q5_K", 256, 176},
    /* 14 */ {"Q6_K", 256, 210},  /* 15 */ {"Q8_K", 256, 292},
    /* 16 */ {"IQ2_XXS", 256, 66}, /* 17 */ {"IQ2_XS", 256, 74},
    /* 18 */ {"IQ3_XXS", 256, 98}, /* 19 */ {"IQ1_S", 256, 50},
    /* 20 */ {"IQ4_NL", 32, 18},  /* 21 */ {"IQ3_S", 256, 110},
    /* 22 */ {"IQ2_S", 256, 82},  /* 23 */ {"IQ4_XS", 256, 136},
    /* 24 */ {"I8", 1, 1},        /* 25 */ {"I16", 1, 2},
    /* 26 */ {"I32", 1, 4},       /* 27 */ {"I64", 1, 8},
    /* 28 */ {"F64", 1, 8},       /* 29 */ {"IQ1_M", 256, 56},
    /* 30 */ {"BF16", 1, 2},      /* 31 */ {NULL, 0, 0},
    /* 32 */ {NULL, 0, 0},        /* 33 */ {NULL, 0, 0},
    /* 34 */ {"TQ1_0", 256, 54},  /* 35 */ {"TQ2_0", 256, 66},
    /* 36 */ {NULL, 0, 0},        /* 37 */ {NULL, 0, 0},
    /* 38 */ {NULL, 0, 0},        /* 39 */ {"MXFP4", 32, 17},
    /* 40 */ {"NVFP4", 64, 36},   /* 41 */ {"Q1_0", 128, 18},
    /* 42 */ {"Q2_0", 64, 18},    /* 43 */ {"F8_E4M3", 1, 1},
};

const ggml_type_info *ggml_type_lookup(uint32_t type)
{
    if (type >= GGML_TYPE_COUNT_KNOWN || GGML_TYPES[type].name == NULL) {
        return NULL;
    }
    return &GGML_TYPES[type];
}

/* general.file_type values (llama.cpp enum llama_ftype). Note these ids are
 * NOT ggml tensor type ids: ftype 7 is Q8_0 but tensor type 8 is Q8_0. */
const char *gguf_ftype_name(uint32_t ftype)
{
    static const char *const NAMES[] = {
        "F32", "F16", "Q4_0", "Q4_1", NULL, NULL, NULL, "Q8_0", "Q5_0",
        "Q5_1", "Q2_K", "Q3_K_S", "Q3_K_M", "Q3_K_L", "Q4_K_S", "Q4_K_M",
        "Q5_K_S", "Q5_K_M", "Q6_K", "IQ2_XXS", "IQ2_XS", "Q2_K_S", "IQ3_XS",
        "IQ3_XXS", "IQ1_S", "IQ4_NL", "IQ3_S", "IQ3_M", "IQ2_S", "IQ2_M",
        "IQ4_XS", "IQ1_M", "BF16", NULL, NULL, NULL, "TQ1_0", "TQ2_0",
        "MXFP4_MOE", "NVFP4", "Q1_0", "Q2_0", "F8_E4M3",
    };
    if (ftype == 1024) return "GUESSED";
    if (ftype >= sizeof(NAMES) / sizeof(NAMES[0])) return NULL;
    return NAMES[ftype];
}

const char *gguf_value_type_name(gguf_value_type t)
{
    static const char *const NAMES[GGUF_TYPE_COUNT] = {
        "uint8", "int8", "uint16", "int16", "uint32", "int32", "float32",
        "bool", "string", "array", "uint64", "int64", "float64",
    };
    if ((unsigned)t >= GGUF_TYPE_COUNT) return "invalid";
    return NAMES[t];
}

const char *gguf_status_code(gguf_status s)
{
    switch (s) {
    case GGUF_OK: return "OK";
    case GGUF_ERR_IO: return "IO_ERROR";
    case GGUF_ERR_BAD_MAGIC: return "BAD_MAGIC";
    case GGUF_ERR_UNSUPPORTED_VERSION: return "UNSUPPORTED_VERSION";
    case GGUF_ERR_TRUNCATED: return "TRUNCATED";
    case GGUF_ERR_CORRUPT: return "CORRUPT";
    case GGUF_ERR_LIMIT: return "LIMIT_EXCEEDED";
    case GGUF_ERR_UNSUPPORTED_TENSOR_TYPE: return "UNSUPPORTED_TENSOR_TYPE";
    case GGUF_ERR_NOMEM: return "OUT_OF_MEMORY";
    }
    return "UNKNOWN";
}

/* Fixed on-disk size of scalar value types; 0 for string/array. */
static uint64_t value_type_size(gguf_value_type t)
{
    switch (t) {
    case GGUF_TYPE_UINT8: case GGUF_TYPE_INT8: case GGUF_TYPE_BOOL: return 1;
    case GGUF_TYPE_UINT16: case GGUF_TYPE_INT16: return 2;
    case GGUF_TYPE_UINT32: case GGUF_TYPE_INT32: case GGUF_TYPE_FLOAT32: return 4;
    case GGUF_TYPE_UINT64: case GGUF_TYPE_INT64: case GGUF_TYPE_FLOAT64: return 8;
    default: return 0;
    }
}

/* ------------------------------------------------------------------ */
/* Errors                                                              */
/* ------------------------------------------------------------------ */

static gguf_status fail_at(gguf_error *err, gguf_status st, int has_off,
                           uint64_t off, const char *fmt, ...) PRINTF_LIKE(5, 6);

static gguf_status fail_at(gguf_error *err, gguf_status st, int has_off,
                           uint64_t off, const char *fmt, ...)
{
    va_list ap;
    err->status = st;
    err->has_offset = has_off;
    err->offset = off;
    va_start(ap, fmt);
    vsnprintf(err->message, sizeof(err->message), fmt, ap);
    va_end(ap);
    return st;
}

#define FAIL(st, off, ...) fail_at(err, (st), 1, (off), __VA_ARGS__)
#define NOMEM(off) fail_at(err, GGUF_ERR_NOMEM, 1, (off), "out of memory")

/* ------------------------------------------------------------------ */
/* Reader: one struct, two backends (memory for tests, FILE* for CLI)   */
/* ------------------------------------------------------------------ */

typedef struct {
    FILE *fp;
    const uint8_t *mem;
    uint64_t size;
    uint64_t pos; /* invariant: pos <= size, so size - pos never wraps */
} reader;

static uint64_t remaining(const reader *r) { return r->size - r->pos; }

static gguf_status rd_bytes(reader *r, void *dst, uint64_t n, const char *what,
                            gguf_error *err)
{
    if (n > remaining(r)) {
        return FAIL(GGUF_ERR_TRUNCATED, r->pos,
                    "file ends while reading %s: need %" PRIu64
                    " bytes, %" PRIu64 " remain", what, n, remaining(r));
    }
    if (n == 0) return GGUF_OK;
    if ((uint64_t)(size_t)n != n) {
        return FAIL(GGUF_ERR_LIMIT, r->pos, "%s too large for this platform", what);
    }
    if (r->mem != NULL) {
        memcpy(dst, r->mem + r->pos, (size_t)n);
    } else if (fread(dst, 1, (size_t)n, r->fp) != (size_t)n) {
        if (ferror(r->fp)) {
            return FAIL(GGUF_ERR_IO, r->pos, "read error while reading %s: %s",
                        what, strerror(errno));
        }
        return FAIL(GGUF_ERR_TRUNCATED, r->pos,
                    "file ends while reading %s (file shrank?)", what);
    }
    r->pos += n;
    return GGUF_OK;
}

/* Skip n bytes without reading them. The bound check comes first, so we
 * never seek past EOF (fseek itself would happily allow that). */
static gguf_status rd_skip(reader *r, uint64_t n, const char *what, gguf_error *err)
{
    if (n > remaining(r)) {
        return FAIL(GGUF_ERR_TRUNCATED, r->pos,
                    "file ends while skipping %s: need %" PRIu64
                    " bytes, %" PRIu64 " remain", what, n, remaining(r));
    }
    if (r->fp != NULL && n > 0) {
        if (FSEEK64(r->fp, (file_off)n, SEEK_CUR) != 0) {
            return FAIL(GGUF_ERR_IO, r->pos, "seek failed while skipping %s", what);
        }
    }
    r->pos += n;
    return GGUF_OK;
}

/*
 * GGUF is little-endian: the least significant byte comes first, so the
 * bytes 04 03 02 01 mean 0x01020304. Building the value from individual
 * bytes with shifts gives the right answer on any CPU, unlike memcpy-ing
 * into a uint32_t, which would only work on little-endian hosts.
 */
static gguf_status rd_uint(reader *r, unsigned nbytes, uint64_t *out,
                           const char *what, gguf_error *err)
{
    uint8_t b[8];
    uint64_t v = 0;
    unsigned k;
    gguf_status st = rd_bytes(r, b, nbytes, what, err);
    if (st != GGUF_OK) return st;
    for (k = 0; k < nbytes; k++) {
        v |= (uint64_t)b[k] << (8u * k);
    }
    *out = v;
    return GGUF_OK;
}

static gguf_status rd_u32(reader *r, uint32_t *out, const char *what, gguf_error *err)
{
    uint64_t v;
    gguf_status st = rd_uint(r, 4, &v, what, err);
    if (st == GGUF_OK) *out = (uint32_t)v;
    return st;
}

static gguf_status rd_u64(reader *r, uint64_t *out, const char *what, gguf_error *err)
{
    return rd_uint(r, 8, out, what, err);
}

/* Two's-complement reinterpretation of an nbits-wide unsigned value.
 * A plain cast of an out-of-range value to a signed type is
 * implementation-defined in C99, so we do the arithmetic explicitly. */
static int64_t to_signed(uint64_t u, unsigned nbits)
{
    if (nbits < 64) {
        uint64_t sign = (uint64_t)1 << (nbits - 1);
        if (u & sign) return (int64_t)u - ((int64_t)1 << nbits);
        return (int64_t)u;
    }
    if (u <= (uint64_t)INT64_MAX) return (int64_t)u;
    return -(int64_t)(~u) - 1;
}

/* ------------------------------------------------------------------ */
/* Helpers                                                             */
/* ------------------------------------------------------------------ */

/* Ensure *arr has room for `need` elements; grows by doubling. */
static int grow(void **arr, uint64_t *cap, size_t elem, uint64_t need)
{
    uint64_t ncap, bytes;
    void *p;
    if (need <= *cap) return 0;
    ncap = *cap ? *cap : 16;
    while (ncap < need) {
        if (u64_mul(ncap, 2, &ncap)) return 1;
    }
    if (u64_mul(ncap, elem, &bytes) || (uint64_t)(size_t)bytes != bytes) return 1;
    p = realloc(*arr, (size_t)bytes);
    if (p == NULL) return 1;
    *arr = p;
    *cap = ncap;
    return 0;
}

static int cmp_str(const void *a, const void *b)
{
    return strcmp(*(const char *const *)a, *(const char *const *)b);
}

/* Sorts `list` in place and returns the first duplicate, or NULL.
 * O(n log n), so a million tiny keys can't trigger an O(n^2) slowdown. */
static const char *find_duplicate(const char **list, size_t n)
{
    size_t i;
    if (n < 2) return NULL;
    qsort((void *)list, n, sizeof(list[0]), cmp_str);
    for (i = 1; i < n; i++) {
        if (strcmp(list[i - 1], list[i]) == 0) return list[i];
    }
    return NULL;
}

/* Read a length-prefixed string into a new NUL-terminated buffer.
 * Caller has already decided the length is acceptable (<= max). */
static gguf_status read_string_body(reader *r, uint64_t len, char **out,
                                    const char *what, gguf_error *err)
{
    char *s;
    gguf_status st;
    if (len > remaining(r)) {
        return FAIL(GGUF_ERR_TRUNCATED, r->pos,
                    "%s length %" PRIu64 " exceeds remaining %" PRIu64 " bytes",
                    what, len, remaining(r));
    }
    s = (char *)malloc((size_t)len + 1);
    if (s == NULL) return NOMEM(r->pos);
    st = rd_bytes(r, s, len, what, err);
    if (st != GGUF_OK) { free(s); return st; }
    s[len] = '\0';
    *out = s;
    return GGUF_OK;
}

/* ------------------------------------------------------------------ */
/* Metadata                                                            */
/* ------------------------------------------------------------------ */

static gguf_status read_key(reader *r, char **out, gguf_error *err)
{
    uint64_t start = r->pos, len;
    char *key = NULL;
    gguf_status st = rd_u64(r, &len, "key length", err);
    if (st != GGUF_OK) return st;
    if (len == 0) return FAIL(GGUF_ERR_CORRUPT, start, "empty metadata key");
    if (len > GGUF_MAX_KEY_LEN) {
        return FAIL(GGUF_ERR_CORRUPT, start, "metadata key length %" PRIu64
                    " exceeds GGUF maximum of %u", len, GGUF_MAX_KEY_LEN);
    }
    st = read_string_body(r, len, &key, "key", err);
    if (st != GGUF_OK) return st;
    if (memchr(key, '\0', (size_t)len) != NULL) {
        free(key);
        return FAIL(GGUF_ERR_CORRUPT, start, "metadata key contains a NUL byte");
    }
    *out = key;
    return GGUF_OK;
}

/* Skip an array's elements; only its type and count are kept. */
static gguf_status read_array(reader *r, gguf_kv *kv, gguf_error *err)
{
    uint64_t start = r->pos, count, esize, bytes;
    uint32_t et;
    gguf_status st = rd_u32(r, &et, "array element type", err);
    if (st != GGUF_OK) return st;
    if (et >= GGUF_TYPE_COUNT) {
        return FAIL(GGUF_ERR_CORRUPT, start, "key '%s': invalid array element type %"
                    PRIu32, kv->key, et);
    }
    if (et == GGUF_TYPE_ARRAY) {
        return FAIL(GGUF_ERR_CORRUPT, start,
                    "key '%s': nested arrays are not supported (llama.cpp rejects them)",
                    kv->key);
    }
    st = rd_u64(r, &count, "array count", err);
    if (st != GGUF_OK) return st;

    if (et == GGUF_TYPE_STRING) {
        uint64_t i, slen;
        /* Each element needs at least its 8-byte length prefix. Checking
         * up front stops a fake 2^64 count before we start looping. */
        if (count > remaining(r) / 8) {
            return FAIL(GGUF_ERR_TRUNCATED, r->pos, "key '%s': string array count %"
                        PRIu64 " exceeds remaining %" PRIu64 " bytes",
                        kv->key, count, remaining(r));
        }
        for (i = 0; i < count; i++) {
            st = rd_u64(r, &slen, "array string length", err);
            if (st != GGUF_OK) return st;
            st = rd_skip(r, slen, "array string", err);
            if (st != GGUF_OK) return st;
        }
    } else {
        esize = value_type_size((gguf_value_type)et);
        if (u64_mul(count, esize, &bytes) || bytes > remaining(r)) {
            return FAIL(GGUF_ERR_TRUNCATED, r->pos, "key '%s': array of %" PRIu64
                        " x %" PRIu64 "-byte elements exceeds remaining %" PRIu64
                        " bytes", kv->key, count, esize, remaining(r));
        }
        st = rd_skip(r, bytes, "array data", err);
        if (st != GGUF_OK) return st;
    }
    kv->v.arr.elem_type = (gguf_value_type)et;
    kv->v.arr.count = count;
    kv->type = GGUF_TYPE_ARRAY;
    return GGUF_OK;
}

static gguf_status read_value(reader *r, gguf_kv *kv, uint32_t type, gguf_error *err)
{
    uint64_t u;
    gguf_status st;

    switch (type) {
    case GGUF_TYPE_UINT8: case GGUF_TYPE_UINT16:
    case GGUF_TYPE_UINT32: case GGUF_TYPE_UINT64:
        st = rd_uint(r, (unsigned)value_type_size((gguf_value_type)type), &u, "value", err);
        if (st != GGUF_OK) return st;
        kv->v.u = u;
        break;
    case GGUF_TYPE_INT8: case GGUF_TYPE_INT16:
    case GGUF_TYPE_INT32: case GGUF_TYPE_INT64: {
        unsigned n = (unsigned)value_type_size((gguf_value_type)type);
        st = rd_uint(r, n, &u, "value", err);
        if (st != GGUF_OK) return st;
        kv->v.i = to_signed(u, 8u * n);
        break;
    }
    case GGUF_TYPE_FLOAT32: {
        float f;
        uint32_t bits;
        st = rd_uint(r, 4, &u, "value", err);
        if (st != GGUF_OK) return st;
        bits = (uint32_t)u;
        memcpy(&f, &bits, sizeof(f)); /* bit copy, avoids aliasing UB */
        kv->v.f = (double)f;
        break;
    }
    case GGUF_TYPE_FLOAT64: {
        double d;
        st = rd_uint(r, 8, &u, "value", err);
        if (st != GGUF_OK) return st;
        memcpy(&d, &u, sizeof(d));
        kv->v.f = d;
        break;
    }
    case GGUF_TYPE_BOOL:
        st = rd_uint(r, 1, &u, "value", err);
        if (st != GGUF_OK) return st;
        kv->v.u = (u != 0); /* llama.cpp: any non-zero byte is true */
        break;
    case GGUF_TYPE_STRING: {
        uint64_t len;
        st = rd_u64(r, &len, "string length", err);
        if (st != GGUF_OK) return st;
        kv->v.str.len = len;
        if (len > GGUF_MAX_STORED_STRING) {
            st = rd_skip(r, len, "string value", err);
            if (st != GGUF_OK) return st;
            kv->v.str.omitted = 1;
        } else {
            st = read_string_body(r, len, &kv->v.str.data, "string value", err);
            if (st != GGUF_OK) return st;
        }
        break;
    }
    case GGUF_TYPE_ARRAY:
        return read_array(r, kv, err);
    default:
        return FAIL(GGUF_ERR_CORRUPT, r->pos - 4, "key '%s': invalid value type %"
                    PRIu32, kv->key, type);
    }
    kv->type = (gguf_value_type)type;
    return GGUF_OK;
}

/* ------------------------------------------------------------------ */
/* Main parse                                                          */
/* ------------------------------------------------------------------ */

static gguf_status parse(reader *r, gguf_file *gf, gguf_error *err)
{
    uint8_t magic[4];
    uint64_t n_kv, n_tensors, i, cap_kv = 0, cap_t = 0, cap_names = 0;
    const char **keylist = NULL;
    char **names = NULL;
    uint64_t n_names = 0;
    const char *dup;
    const gguf_kv *align_kv;
    gguf_status st;

    /* ---- header (24 bytes) ---- */
    st = rd_bytes(r, magic, 4, "magic", err);
    if (st != GGUF_OK) goto fail;
    if (memcmp(magic, "GGUF", 4) != 0) {
        st = FAIL(GGUF_ERR_BAD_MAGIC, 0, "not a GGUF file (magic bytes are not 'GGUF')");
        goto fail;
    }
    st = rd_u32(r, &gf->version, "version", err);
    if (st != GGUF_OK) goto fail;
    if (gf->version == 0) {
        st = FAIL(GGUF_ERR_UNSUPPORTED_VERSION, 4, "invalid GGUF version 0");
        goto fail;
    }
    /* A big-endian v3 file read as little-endian gives 0x03000000: the low
     * 16 bits are zero, which no real version number has. */
    if ((gf->version & 0xFFFFu) == 0) {
        st = FAIL(GGUF_ERR_UNSUPPORTED_VERSION, 4, "GGUF version 0x%08" PRIx32
                  " looks byte-swapped: big-endian GGUF files are not supported",
                  gf->version);
        goto fail;
    }
    if (gf->version == 1) {
        st = FAIL(GGUF_ERR_UNSUPPORTED_VERSION, 4,
                  "GGUF v1 is not supported (re-convert the model to v3)");
        goto fail;
    }
    if (gf->version > 3) {
        st = FAIL(GGUF_ERR_UNSUPPORTED_VERSION, 4, "GGUF version %" PRIu32
                  " is newer than supported (2-3)", gf->version);
        goto fail;
    }
    st = rd_u64(r, &n_tensors, "tensor count", err);
    if (st != GGUF_OK) goto fail;
    st = rd_u64(r, &n_kv, "metadata count", err);
    if (st != GGUF_OK) goto fail;
    if (n_tensors > GGUF_MAX_ENTRIES) {
        st = FAIL(GGUF_ERR_LIMIT, 8, "tensor count %" PRIu64 " exceeds limit %u",
                  n_tensors, GGUF_MAX_ENTRIES);
        goto fail;
    }
    if (n_kv > GGUF_MAX_ENTRIES) {
        st = FAIL(GGUF_ERR_LIMIT, 16, "metadata count %" PRIu64 " exceeds limit %u",
                  n_kv, GGUF_MAX_ENTRIES);
        goto fail;
    }

    /* ---- metadata key-value pairs ---- */
    for (i = 0; i < n_kv; i++) {
        gguf_kv *kv;
        uint32_t type;
        uint64_t type_pos;
        if (grow((void **)&gf->kvs, &cap_kv, sizeof(gguf_kv), i + 1)) {
            st = NOMEM(r->pos);
            goto fail;
        }
        kv = &gf->kvs[i];
        memset(kv, 0, sizeof(*kv));
        kv->type = GGUF_TYPE_UINT8; /* nothing to free until a real type is set */
        st = read_key(r, &kv->key, err);
        if (st != GGUF_OK) goto fail;
        gf->kv_count = i + 1; /* from here gguf_free owns this entry */

        type_pos = r->pos;
        st = rd_u32(r, &type, "value type", err);
        if (st != GGUF_OK) goto fail;
        if (type >= GGUF_TYPE_COUNT) {
            st = FAIL(GGUF_ERR_CORRUPT, type_pos, "key '%s': invalid value type %"
                      PRIu32, kv->key, type);
            goto fail;
        }
        st = read_value(r, kv, type, err);
        if (st != GGUF_OK) goto fail;
    }

    if (gf->kv_count > 1) {
        keylist = (const char **)malloc((size_t)gf->kv_count * sizeof(*keylist));
        if (keylist == NULL) { st = NOMEM(r->pos); goto fail; }
        for (i = 0; i < gf->kv_count; i++) keylist[i] = gf->kvs[i].key;
        dup = find_duplicate(keylist, (size_t)gf->kv_count);
        if (dup != NULL) {
            st = FAIL(GGUF_ERR_CORRUPT, r->pos, "duplicate metadata key '%s'", dup);
            goto fail;
        }
        free(keylist);
        keylist = NULL;
    }

    /* ---- alignment: data section starts at a multiple of this ---- */
    gf->alignment = GGUF_DEFAULT_ALIGNMENT;
    align_kv = gguf_find(gf, "general.alignment");
    if (align_kv != NULL) {
        if (align_kv->type != GGUF_TYPE_UINT32) {
            st = FAIL(GGUF_ERR_CORRUPT, r->pos, "general.alignment must be uint32, got %s",
                      gguf_value_type_name(align_kv->type));
            goto fail;
        }
        if (align_kv->v.u == 0 || (align_kv->v.u & (align_kv->v.u - 1)) != 0) {
            st = FAIL(GGUF_ERR_CORRUPT, r->pos, "general.alignment %" PRIu64
                      " is not a power of two", align_kv->v.u);
            goto fail;
        }
        gf->alignment = (uint32_t)align_kv->v.u;
    }

    /* ---- tensor infos (shapes and types only; data is never read) ---- */
    for (i = 0; i < n_tensors; i++) {
        gguf_tensor *t;
        const ggml_type_info *ti;
        uint64_t start = r->pos, nlen, j;
        char *name = NULL;

        if (grow((void **)&gf->tensors, &cap_t, sizeof(gguf_tensor), i + 1) ||
            grow((void **)&names, &cap_names, sizeof(char *), i + 1)) {
            st = NOMEM(r->pos);
            goto fail;
        }
        t = &gf->tensors[i];
        memset(t, 0, sizeof(*t));

        st = rd_u64(r, &nlen, "tensor name length", err);
        if (st != GGUF_OK) goto fail;
        if (nlen >= GGUF_MAX_TENSOR_NAME) {
            st = FAIL(GGUF_ERR_CORRUPT, start, "tensor %" PRIu64 ": name length %" PRIu64
                      " must be < %u", i, nlen, GGUF_MAX_TENSOR_NAME);
            goto fail;
        }
        st = read_string_body(r, nlen, &name, "tensor name", err);
        if (st != GGUF_OK) goto fail;
        names[n_names++] = name;
        if (memchr(name, '\0', (size_t)nlen) != NULL) {
            st = FAIL(GGUF_ERR_CORRUPT, start, "tensor %" PRIu64
                      ": name contains a NUL byte", i);
            goto fail;
        }

        st = rd_u32(r, &t->n_dims, "tensor n_dims", err);
        if (st != GGUF_OK) goto fail;
        if (t->n_dims > GGUF_MAX_DIMS) {
            st = FAIL(GGUF_ERR_CORRUPT, start, "tensor '%s': %" PRIu32
                      " dimensions (max %u)", name, t->n_dims, GGUF_MAX_DIMS);
            goto fail;
        }
        t->n_elements = 1;
        for (j = 0; j < GGUF_MAX_DIMS; j++) {
            t->dims[j] = 1;
            if (j < t->n_dims) {
                st = rd_u64(r, &t->dims[j], "tensor dimension", err);
                if (st != GGUF_OK) goto fail;
                if (t->dims[j] > (uint64_t)INT64_MAX) {
                    st = FAIL(GGUF_ERR_CORRUPT, start, "tensor '%s': dimension %"
                              PRIu64 " is negative as int64", name, j);
                    goto fail;
                }
            }
            if (u64_mul(t->n_elements, t->dims[j], &t->n_elements) ||
                t->n_elements > (uint64_t)INT64_MAX) {
                st = FAIL(GGUF_ERR_CORRUPT, start,
                          "tensor '%s': element count overflows int64", name);
                goto fail;
            }
        }

        st = rd_u32(r, &t->ggml_type, "tensor type", err);
        if (st != GGUF_OK) goto fail;
        ti = ggml_type_lookup(t->ggml_type);
        if (ti == NULL) {
            st = FAIL(GGUF_ERR_UNSUPPORTED_TENSOR_TYPE, start, "tensor '%s': unknown or"
                      " removed ggml type %" PRIu32, name, t->ggml_type);
            goto fail;
        }
        /* Quantized types store whole blocks per row, so a row must hold a
         * whole number of blocks. */
        if (t->dims[0] % ti->block_size != 0) {
            st = FAIL(GGUF_ERR_CORRUPT, start, "tensor '%s': row size %" PRIu64
                      " is not a multiple of %s block size %" PRIu32,
                      name, t->dims[0], ti->name, ti->block_size);
            goto fail;
        }
        if (u64_mul(t->n_elements / ti->block_size, ti->type_size, &t->n_bytes)) {
            st = FAIL(GGUF_ERR_CORRUPT, start, "tensor '%s': byte size overflows", name);
            goto fail;
        }

        st = rd_u64(r, &t->offset, "tensor offset", err);
        if (st != GGUF_OK) goto fail;
        if (t->offset % gf->alignment != 0) {
            st = FAIL(GGUF_ERR_CORRUPT, start, "tensor '%s': offset %" PRIu64
                      " is not a multiple of alignment %" PRIu32,
                      name, t->offset, gf->alignment);
            goto fail;
        }
        gf->tensor_count = i + 1;
    }

    if (n_names > 1) {
        dup = find_duplicate((const char **)names, (size_t)n_names);
        if (dup != NULL) {
            st = FAIL(GGUF_ERR_CORRUPT, r->pos, "duplicate tensor name '%s'", dup);
            goto fail;
        }
    }

    /* ---- data section offset and expected file size ----
     * align_up(x, a) = (x + a - 1) & ~(a - 1), valid because a is a power
     * of two. llama.cpp only pads when there is at least one tensor. */
    gf->data_offset = r->pos;
    if (gf->tensor_count > 0) {
        uint64_t a = gf->alignment, x;
        if (u64_add(r->pos, a - 1, &x)) {
            st = FAIL(GGUF_ERR_CORRUPT, r->pos, "data offset overflows");
            goto fail;
        }
        gf->data_offset = x & ~(a - 1);
    }
    gf->expected_size = gf->data_offset;
    for (i = 0; i < gf->tensor_count; i++) {
        const gguf_tensor *t = &gf->tensors[i];
        uint64_t end;
        if (u64_add(gf->data_offset, t->offset, &end) ||
            u64_add(end, t->n_bytes, &end)) {
            st = FAIL(GGUF_ERR_CORRUPT, gf->data_offset,
                      "tensor '%s': offset + size overflows", names[i]);
            goto fail;
        }
        if (end > gf->expected_size) gf->expected_size = end;
    }

    for (i = 0; i < n_names; i++) free(names[i]);
    free(names);
    return GGUF_OK;

fail:
    free(keylist);
    for (i = 0; i < n_names; i++) free(names[i]);
    free(names);
    gguf_free(gf);
    return st;
}

gguf_status gguf_parse_buffer(const uint8_t *buf, size_t len, gguf_file *out,
                              gguf_error *err)
{
    reader r;
    memset(out, 0, sizeof(*out));
    memset(err, 0, sizeof(*err));
    r.fp = NULL;
    r.mem = buf;
    r.size = (uint64_t)len;
    r.pos = 0;
    out->file_size = r.size;
    return parse(&r, out, err);
}

gguf_status gguf_parse_file(const char *path, gguf_file *out, gguf_error *err)
{
    reader r;
    file_off end;
    gguf_status st;
    FILE *fp;

    memset(out, 0, sizeof(*out));
    memset(err, 0, sizeof(*err));
    fp = fopen(path, "rb");
    if (fp == NULL) {
        return fail_at(err, GGUF_ERR_IO, 0, 0, "cannot open file: %s", strerror(errno));
    }
    if (FSEEK64(fp, 0, SEEK_END) != 0 || (end = FTELL64(fp)) < 0 ||
        FSEEK64(fp, 0, SEEK_SET) != 0) {
        fclose(fp);
        return fail_at(err, GGUF_ERR_IO, 0, 0, "cannot determine file size: %s",
                       strerror(errno));
    }
    r.fp = fp;
    r.mem = NULL;
    r.size = (uint64_t)end;
    r.pos = 0;
    out->file_size = r.size;
    st = parse(&r, out, err);
    if (st == GGUF_OK) out->file_size = r.size; /* parse() zeroes on failure */
    fclose(fp);
    return st;
}

void gguf_free(gguf_file *gf)
{
    uint64_t i;
    if (gf == NULL) return;
    for (i = 0; i < gf->kv_count; i++) {
        free(gf->kvs[i].key);
        if (gf->kvs[i].type == GGUF_TYPE_STRING) free(gf->kvs[i].v.str.data);
    }
    free(gf->kvs);
    free(gf->tensors);
    memset(gf, 0, sizeof(*gf));
}

const gguf_kv *gguf_find(const gguf_file *gf, const char *key)
{
    uint64_t i;
    for (i = 0; i < gf->kv_count; i++) {
        if (strcmp(gf->kvs[i].key, key) == 0) return &gf->kvs[i];
    }
    return NULL;
}
