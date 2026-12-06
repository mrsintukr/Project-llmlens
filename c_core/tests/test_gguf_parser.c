/*
 * test_gguf_parser.c - parser tests on synthetic GGUF bytes.
 *
 * Covers valid files, every rejection rule, length/count abuse, every
 * truncation point of a real-shaped file, and a deterministic random-mutation
 * run. Run under `make asan` to turn any out-of-bounds access or leak into a
 * hard failure.
 */
#include "harness.h"
#include "model_info.h"

#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define EXPECT(g, want)                                         \
    do {                                                        \
        gguf_file gf_;                                          \
        gguf_error e_;                                          \
        gguf_status s_ = parse_gbuf((g), &gf_, &e_);            \
        CHECK_STATUS(s_, (want), &e_);                          \
        gguf_free(&gf_);                                        \
    } while (0)

/* Header with one KV pair; the caller appends the KV bytes. */
static void one_kv(gbuf *g)
{
    gb_init(g);
    gb_header(g, 3, 0, 1);
}

/* Header with one tensor and no KVs. */
static void one_tensor(gbuf *g, const char *name, uint32_t n_dims, const uint64_t *dims,
                       uint32_t type, uint64_t offset)
{
    gb_init(g);
    gb_header(g, 3, 1, 0);
    gb_tensor(g, name, n_dims, dims, type, offset);
}

/* ------------------------------------------------------------------ */

static void t_minimal(void)
{
    gbuf g;
    gguf_file gf;
    gguf_error e;
    h_section("minimal valid file");
    gb_init(&g);
    gb_header(&g, 3, 0, 0);
    CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
    CHECK_EQ_U64(gf.version, 3);
    CHECK_EQ_U64(gf.kv_count, 0);
    CHECK_EQ_U64(gf.tensor_count, 0);
    CHECK_EQ_U64(gf.alignment, 32);
    CHECK_EQ_U64(gf.data_offset, 24); /* no tensors -> no padding (llama.cpp) */
    CHECK_EQ_U64(gf.expected_size, 24);
    gguf_free(&gf);
    gb_free(&g);

    gb_init(&g);
    gb_header(&g, 2, 0, 0);
    EXPECT(&g, GGUF_OK); /* v2 has the same layout as v3 */
    gb_free(&g);
}

static void t_fixture(void)
{
    gbuf g;
    fixture_layout lay;
    gguf_file gf;
    gguf_error e;
    const gguf_kv *kv;

    h_section("Qwen2-like fixture");
    build_qwen2_fixture(&g, &lay);
    CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
    CHECK_EQ_U64(gf.kv_count, 13);
    CHECK_EQ_U64(gf.tensor_count, 3);
    CHECK_EQ_U64(gf.data_offset, lay.data_offset);
    CHECK_EQ_U64(gf.data_offset % 32, 0);
    CHECK_EQ_U64(gf.expected_size, lay.full_size);
    CHECK_EQ_U64(gf.file_size, lay.full_size);
    if (gf.tensor_count == 3) {
        CHECK_EQ_U64(gf.tensors[0].n_elements, 1024);
        CHECK_EQ_U64(gf.tensors[0].n_bytes, 576);
        CHECK_EQ_U64(gf.tensors[1].n_bytes, 1024);
        CHECK_EQ_U64(gf.tensors[2].n_bytes, 420);
        CHECK_EQ_U64(gf.tensors[2].offset, 1600);
        CHECK_EQ_U64(gf.tensors[1].dims[1], 1); /* unused dims are 1 */
    }
    kv = gguf_find(&gf, "general.architecture");
    CHECK(kv != NULL && kv->type == GGUF_TYPE_STRING);
    if (kv) CHECK_STR(kv->v.str.data, "qwen2");
    kv = gguf_find(&gf, "tokenizer.ggml.tokens");
    CHECK(kv != NULL && kv->type == GGUF_TYPE_ARRAY);
    if (kv) {
        CHECK_EQ_U64(kv->v.arr.elem_type, GGUF_TYPE_STRING);
        CHECK_EQ_U64(kv->v.arr.count, 3);
    }
    kv = gguf_find(&gf, "qwen2.rope.freq_base");
    CHECK(kv != NULL && kv->type == GGUF_TYPE_FLOAT32 && kv->v.f == 1000000.0);
    CHECK(gguf_find(&gf, "does.not.exist") == NULL);
    gguf_free(&gf);
    gb_free(&g);
}

static void raw_kv(gbuf *g, const char *key, uint32_t type)
{
    gb_str(g, key);
    gb_u32(g, type);
}

static void t_value_types(void)
{
    static const uint8_t le_bytes[4] = {0x04, 0x03, 0x02, 0x01};
    gbuf g;
    gguf_file gf;
    gguf_error e;
    const gguf_kv *kv;

    h_section("all value types + little-endian decoding");
    gb_init(&g);
    gb_header(&g, 3, 0, 12);
    raw_kv(&g, "t.u8", GGUF_TYPE_UINT8);    gb_u8(&g, 0xFF);
    raw_kv(&g, "t.i8", GGUF_TYPE_INT8);     gb_u8(&g, 0xFF);
    raw_kv(&g, "t.u16", GGUF_TYPE_UINT16);  gb_u16(&g, 0xBEEF);
    raw_kv(&g, "t.i16", GGUF_TYPE_INT16);   gb_u16(&g, 0x8000);
    raw_kv(&g, "t.u32", GGUF_TYPE_UINT32);  gb_bytes(&g, le_bytes, 4);
    raw_kv(&g, "t.i32", GGUF_TYPE_INT32);   gb_u32(&g, 0x80000000u);
    raw_kv(&g, "t.f32", GGUF_TYPE_FLOAT32); gb_f32(&g, 1.5f);
    raw_kv(&g, "t.bool", GGUF_TYPE_BOOL);   gb_u8(&g, 2);
    raw_kv(&g, "t.str", GGUF_TYPE_STRING);  gb_strn(&g, "h\xc3\xa9llo\0x", 8);
    raw_kv(&g, "t.u64", GGUF_TYPE_UINT64);  gb_u64(&g, UINT64_MAX);
    raw_kv(&g, "t.i64", GGUF_TYPE_INT64);   gb_u64(&g, 0x8000000000000000ull);
    raw_kv(&g, "t.f64", GGUF_TYPE_FLOAT64); gb_f64(&g, -0.125);

    CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
    kv = gguf_find(&gf, "t.u8");  CHECK(kv && kv->v.u == 255);
    kv = gguf_find(&gf, "t.i8");  CHECK(kv && kv->v.i == -1);
    kv = gguf_find(&gf, "t.u16"); CHECK(kv && kv->v.u == 0xBEEF);
    kv = gguf_find(&gf, "t.i16"); CHECK(kv && kv->v.i == -32768);
    kv = gguf_find(&gf, "t.u32"); CHECK(kv && kv->v.u == 0x01020304u);
    kv = gguf_find(&gf, "t.i32"); CHECK(kv && kv->v.i == INT32_MIN);
    kv = gguf_find(&gf, "t.f32"); CHECK(kv && kv->v.f == 1.5);
    kv = gguf_find(&gf, "t.bool"); CHECK(kv && kv->type == GGUF_TYPE_BOOL && kv->v.u == 1);
    kv = gguf_find(&gf, "t.str");
    CHECK(kv && kv->v.str.len == 8 && !kv->v.str.omitted &&
          memcmp(kv->v.str.data, "h\xc3\xa9llo\0x", 8) == 0);
    kv = gguf_find(&gf, "t.u64"); CHECK(kv && kv->v.u == UINT64_MAX);
    kv = gguf_find(&gf, "t.i64"); CHECK(kv && kv->v.i == INT64_MIN);
    kv = gguf_find(&gf, "t.f64"); CHECK(kv && kv->v.f == -0.125);
    gguf_free(&gf);
    gb_free(&g);
}

static void t_arrays(void)
{
    gbuf g;
    gguf_file gf;
    gguf_error e;

    h_section("arrays");
    gb_init(&g);
    gb_header(&g, 3, 0, 3);
    raw_kv(&g, "a.u8", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_UINT8); gb_u64(&g, 3); gb_u8(&g, 1); gb_u8(&g, 2); gb_u8(&g, 3);
    raw_kv(&g, "a.empty", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_STRING); gb_u64(&g, 0);
    raw_kv(&g, "a.f64", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_FLOAT64); gb_u64(&g, 2); gb_f64(&g, 1.0); gb_f64(&g, 2.0);
    CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
    CHECK(gf.kv_count == 3 && gf.kvs[0].v.arr.count == 3 && gf.kvs[1].v.arr.count == 0 &&
          gf.kvs[2].v.arr.elem_type == GGUF_TYPE_FLOAT64);
    gguf_free(&gf);
    gb_free(&g);

    /* String array claiming 5 elements but holding 2. */
    one_kv(&g);
    raw_kv(&g, "a.lie", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_STRING); gb_u64(&g, 5); gb_str(&g, "x"); gb_str(&g, "y");
    /* 18 + 22 = 40 bytes remain = 5 x 8, so the up-front count check passes;
     * the zeros read as two empty strings, then the 5th length is cut off. */
    gb_zeros(&g, 22);
    EXPECT(&g, GGUF_ERR_TRUNCATED);
    gb_free(&g);
}

static void t_header_rejects(void)
{
    gbuf g;
    gguf_file gf;
    gguf_error e;
    gguf_status s;

    h_section("header rejects");
    gb_init(&g);
    EXPECT(&g, GGUF_ERR_TRUNCATED); /* empty file */
    gb_bytes(&g, "GGU", 3);
    EXPECT(&g, GGUF_ERR_TRUNCATED);
    gb_free(&g);

    gb_init(&g);
    gb_bytes(&g, "GGUX", 4); gb_u32(&g, 3); gb_u64(&g, 0); gb_u64(&g, 0);
    EXPECT(&g, GGUF_ERR_BAD_MAGIC);
    gb_free(&g);

    gb_init(&g); gb_header(&g, 0, 0, 0); EXPECT(&g, GGUF_ERR_UNSUPPORTED_VERSION); gb_free(&g);
    gb_init(&g); gb_header(&g, 1, 0, 0); EXPECT(&g, GGUF_ERR_UNSUPPORTED_VERSION); gb_free(&g);
    gb_init(&g); gb_header(&g, 4, 0, 0); EXPECT(&g, GGUF_ERR_UNSUPPORTED_VERSION); gb_free(&g);

    gb_init(&g);
    gb_header(&g, 0x03000000u, 0, 0); /* big-endian v3 */
    s = parse_gbuf(&g, &gf, &e);
    CHECK_STATUS(s, GGUF_ERR_UNSUPPORTED_VERSION, &e);
    CHECK(strstr(e.message, "big-endian") != NULL);
    gb_free(&g);

    gb_init(&g); gb_header(&g, 3, GGUF_MAX_ENTRIES + 1u, 0);
    EXPECT(&g, GGUF_ERR_LIMIT); gb_free(&g);
    gb_init(&g); gb_header(&g, 3, 0, UINT64_MAX);
    EXPECT(&g, GGUF_ERR_LIMIT); gb_free(&g);

    /* Header claims 1000 KVs but the file ends: truncated, no big allocation. */
    gb_init(&g); gb_header(&g, 3, 0, 1000);
    s = parse_gbuf(&g, &gf, &e);
    CHECK_STATUS(s, GGUF_ERR_TRUNCATED, &e);
    CHECK(e.has_offset && e.offset == 24);
    gb_free(&g);
}

static void t_kv_rejects(void)
{
    gbuf g;
    gguf_file gf;
    gguf_error e;

    h_section("metadata rejects");
    one_kv(&g); raw_kv(&g, "k", 13); gb_u32(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);
    one_kv(&g); raw_kv(&g, "k", 0xFFFFFFFFu); gb_u32(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);

    one_kv(&g); raw_kv(&g, "k", GGUF_TYPE_ARRAY);  /* nested array */
    gb_u32(&g, GGUF_TYPE_ARRAY); gb_u64(&g, 1); gb_u32(&g, GGUF_TYPE_UINT8); gb_u64(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);
    one_kv(&g); raw_kv(&g, "k", GGUF_TYPE_ARRAY);
    gb_u32(&g, 13); gb_u64(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);

    one_kv(&g); gb_strn(&g, "", 0); gb_u32(&g, GGUF_TYPE_UINT8); gb_u8(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* empty key */
    one_kv(&g); gb_strn(&g, "ab\0c", 4); gb_u32(&g, GGUF_TYPE_UINT8); gb_u8(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* NUL in key */

    one_kv(&g);                                                /* 65,536-byte key */
    gb_u64(&g, 65536); gb_zeros(&g, 65536); gb_u32(&g, GGUF_TYPE_UINT8); gb_u8(&g, 0);
    memset(g.data + 32, 'k', 65536);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 2);                       /* duplicate key */
    gb_kv_u32(&g, "same", 1); gb_kv_u32(&g, "same", 2);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);

    one_kv(&g); gb_kv_u32(&g, "general.alignment", 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);
    one_kv(&g); gb_kv_u32(&g, "general.alignment", 3);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);
    one_kv(&g); gb_kv_u64(&g, "general.alignment", 32);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* must be uint32 */

    {   /* custom alignment 64 moves the data section */
        const uint64_t d[1] = {16};
        gb_init(&g); gb_header(&g, 3, 1, 1);
        gb_kv_u32(&g, "general.alignment", 64);
        gb_tensor(&g, "t", 1, d, 0, 0);
        CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
        CHECK_EQ_U64(gf.alignment, 64);
        CHECK_EQ_U64(gf.data_offset % 64, 0);
        CHECK(gf.data_offset >= g.len && gf.data_offset < g.len + 64);
        CHECK_EQ_U64(gf.expected_size, gf.data_offset + 64);
        gguf_free(&gf);
        gb_free(&g);
    }
}

static void t_tensor_rejects(void)
{
    static const uint64_t five[5] = {1, 1, 1, 1, 1};
    gbuf g;
    gguf_file gf;
    gguf_error e;
    uint64_t d[2];
    char name[80];

    h_section("tensor rejects");
    one_tensor(&g, "t", 5, five, 0, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);

    d[0] = 0x8000000000000000ull;
    one_tensor(&g, "t", 1, d, 0, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* negative as int64 */
    d[0] = (uint64_t)1 << 32; d[1] = (uint64_t)1 << 32;
    one_tensor(&g, "t", 2, d, 0, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* 2^64 elements */
    d[0] = (uint64_t)1 << 62; d[1] = 2;
    one_tensor(&g, "t", 2, d, 0, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* 2^63 > INT64_MAX */

    d[0] = 32;
    one_tensor(&g, "t", 1, d, 4, 0);
    EXPECT(&g, GGUF_ERR_UNSUPPORTED_TENSOR_TYPE); gb_free(&g); /* removed Q4_2 */
    one_tensor(&g, "t", 1, d, 31, 0);
    EXPECT(&g, GGUF_ERR_UNSUPPORTED_TENSOR_TYPE); gb_free(&g);
    one_tensor(&g, "t", 1, d, 44, 0);
    EXPECT(&g, GGUF_ERR_UNSUPPORTED_TENSOR_TYPE); gb_free(&g); /* newer than table */

    d[0] = 100;
    one_tensor(&g, "t", 1, d, 12, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* 100 % 256 != 0 */

    d[0] = 256;
    one_tensor(&g, "t", 1, d, 0, 16);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* misaligned */
    one_tensor(&g, "t", 1, d, 0, UINT64_MAX - 31);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* offset + size wraps */

    memset(name, 'n', sizeof(name));
    name[64] = '\0';
    one_tensor(&g, name, 1, d, 0, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* 64-byte name */
    name[63] = '\0';
    one_tensor(&g, name, 1, d, 0, 0);
    EXPECT(&g, GGUF_OK); gb_free(&g);                          /* 63 is fine */

    gb_init(&g); gb_header(&g, 3, 1, 0);
    gb_strn(&g, "a\0b", 3); gb_u32(&g, 1); gb_u64(&g, 4); gb_u32(&g, 0); gb_u64(&g, 0);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* NUL in name */

    gb_init(&g); gb_header(&g, 3, 2, 0);
    gb_tensor(&g, "dup", 1, d, 0, 0);
    gb_tensor(&g, "dup", 1, d, 0, 1024);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* duplicate name */

    one_tensor(&g, "scalar", 0, d, 0, 0);                      /* 0-dim tensor */
    CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
    CHECK(gf.tensor_count == 1 && gf.tensors[0].n_elements == 1 && gf.tensors[0].n_bytes == 4);
    gguf_free(&gf);
    gb_free(&g);
}

static void t_length_abuse(void)
{
    gbuf g;
    gguf_file gf;
    gguf_error e;
    const gguf_kv *kv;
    size_t big = (size_t)GGUF_MAX_STORED_STRING + 1;

    h_section("hostile lengths and counts");
    /* If the parser tried to malloc these, ASan would abort the run. */
    one_kv(&g); raw_kv(&g, "s", GGUF_TYPE_STRING); gb_u64(&g, (uint64_t)1 << 63);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);
    one_kv(&g); raw_kv(&g, "s", GGUF_TYPE_STRING); gb_u64(&g, UINT64_MAX);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);
    one_kv(&g); raw_kv(&g, "s", GGUF_TYPE_STRING); gb_u64(&g, 1000); gb_zeros(&g, 999);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);               /* off by one */
    one_kv(&g); gb_u64(&g, UINT64_MAX);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* key length */
    one_kv(&g); gb_u64(&g, 100);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);

    one_kv(&g); raw_kv(&g, "a", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_STRING); gb_u64(&g, UINT64_MAX);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);               /* no 2^64 loop */
    one_kv(&g); raw_kv(&g, "a", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_UINT32); gb_u64(&g, (uint64_t)1 << 62);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);               /* count * 4 wraps */
    one_kv(&g); raw_kv(&g, "a", GGUF_TYPE_ARRAY);
    gb_u32(&g, GGUF_TYPE_STRING); gb_u64(&g, 1); gb_u64(&g, UINT64_MAX);
    EXPECT(&g, GGUF_ERR_TRUNCATED); gb_free(&g);               /* element length */

    gb_init(&g); gb_header(&g, 3, 1, 0); gb_u64(&g, UINT64_MAX);
    EXPECT(&g, GGUF_ERR_CORRUPT); gb_free(&g);                 /* tensor name length */

    /* > 1 MiB string: skipped, length kept, marked omitted. */
    one_kv(&g); raw_kv(&g, "tokenizer.chat_template", GGUF_TYPE_STRING);
    gb_u64(&g, big); gb_zeros(&g, big);
    CHECK_STATUS(parse_gbuf(&g, &gf, &e), GGUF_OK, &e);
    kv = gguf_find(&gf, "tokenizer.chat_template");
    CHECK(kv && kv->v.str.omitted == 1 && kv->v.str.data == NULL && kv->v.str.len == big);
    gguf_free(&gf);
    gb_free(&g);
}

static void t_truncation_sweep(void)
{
    gbuf g;
    fixture_layout lay;
    size_t len;
    int bad_trunc = 0, bad_ok = 0;

    h_section("truncation sweep (every prefix length)");
    build_qwen2_fixture(&g, &lay);
    for (len = 0; len <= lay.full_size; len++) {
        gguf_file gf;
        gguf_error e;
        gguf_status s = gguf_parse_buffer(g.data, len, &gf, &e);
        if (len < lay.infos_end) {
            if (s != GGUF_ERR_TRUNCATED || !e.has_offset || e.offset > len) bad_trunc++;
        } else {
            if (s != GGUF_OK || gf.file_size != len || gf.expected_size != lay.full_size ||
                (gf.file_size >= gf.expected_size) != (len == lay.full_size)) {
                bad_ok++;
            }
        }
        gguf_free(&gf);
    }
    CHECK_EQ_U64(bad_trunc, 0);
    CHECK_EQ_U64(bad_ok, 0);
    gb_free(&g);
}

/* xorshift64: tiny deterministic PRNG so fuzz failures are reproducible. */
static uint64_t rng_next(uint64_t *s)
{
    uint64_t x = *s;
    x ^= x << 13;
    x ^= x >> 7;
    x ^= x << 17;
    *s = x;
    return x;
}

static void t_mutation_fuzz(void)
{
    gbuf g;
    fixture_layout lay;
    uint8_t *buf;
    uint64_t seed = 0x9E3779B97F4A7C15ull;
    int iter, n_ok = 0, bad = 0;

    h_section("mutation fuzz (20,000 deterministic runs)");
    build_qwen2_fixture(&g, &lay);
    buf = (uint8_t *)malloc(g.len);
    CHECK(buf != NULL);
    if (buf == NULL) { gb_free(&g); return; }

    for (iter = 0; iter < 20000; iter++) {
        gguf_file gf;
        gguf_error e;
        gguf_status s;
        int flips = 1 + (int)(rng_next(&seed) % 8), k;
        size_t len = g.len;

        memcpy(buf, g.data, g.len);
        for (k = 0; k < flips; k++) {
            /* Mutate the header/metadata/tensor-info region, where parsing happens. */
            size_t pos = (size_t)(rng_next(&seed) % lay.infos_end);
            uint64_t r = rng_next(&seed);
            buf[pos] = (r & 1) ? (uint8_t)(buf[pos] ^ (1u << ((r >> 1) % 8)))
                               : (uint8_t)(r >> 8);
        }
        if (iter % 4 == 0) len = (size_t)(rng_next(&seed) % (g.len + 1)); /* + truncation */

        s = gguf_parse_buffer(buf, len, &gf, &e);
        if (s == GGUF_OK) {
            model_info mi;
            warning_list w;
            n_ok++;
            memset(&w, 0, sizeof(w));
            model_info_extract(&gf, &mi, &w); /* must also survive odd metadata */
            if (gf.data_offset % gf.alignment != 0 && gf.tensor_count > 0) bad++;
            if (gf.expected_size < gf.data_offset) bad++;
            if (gf.file_size != len) bad++;
        } else if (e.message[0] == '\0') {
            bad++; /* every error must explain itself */
        }
        gguf_free(&gf);
    }
    CHECK_EQ_U64(bad, 0);
    CHECK(n_ok > 0); /* some mutations hit harmless bytes (e.g. string contents) */
    free(buf);
    gb_free(&g);
}

static int write_file(const char *path, const uint8_t *data, size_t n)
{
    FILE *f = fopen(path, "wb");
    size_t w;
    if (f == NULL) return 1;
    w = fwrite(data, 1, n, f);
    if (fclose(f) != 0 || w != n) return 1;
    return 0;
}

static void t_file_backend(const char *tmp_dir)
{
    gbuf g;
    fixture_layout lay;
    gguf_file a, b;
    gguf_error e;
    char path[1024];

    h_section("file backend");
    build_qwen2_fixture(&g, &lay);
    snprintf(path, sizeof(path), "%s/parser_test.gguf", tmp_dir);
    CHECK(write_file(path, g.data, g.len) == 0);
    CHECK_STATUS(gguf_parse_file(path, &a, &e), GGUF_OK, &e);
    CHECK_STATUS(parse_gbuf(&g, &b, &e), GGUF_OK, &e);
    CHECK_EQ_U64(a.file_size, b.file_size);
    CHECK_EQ_U64(a.kv_count, b.kv_count);
    CHECK_EQ_U64(a.tensor_count, b.tensor_count);
    CHECK_EQ_U64(a.data_offset, b.data_offset);
    CHECK_EQ_U64(a.expected_size, b.expected_size);
    gguf_free(&a);
    gguf_free(&b);

    /* Truncated before the end of the tensor table (after fseeko array skips). */
    CHECK(write_file(path, g.data, lay.infos_end - 200) == 0);
    CHECK_STATUS(gguf_parse_file(path, &a, &e), GGUF_ERR_TRUNCATED, &e);
    gguf_free(&a);
    remove(path);

    snprintf(path, sizeof(path), "%s/does-not-exist.gguf", tmp_dir);
    CHECK_STATUS(gguf_parse_file(path, &a, &e), GGUF_ERR_IO, &e);
    CHECK(e.has_offset == 0);
    gb_free(&g);
}

static void t_tables(void)
{
    const ggml_type_info *t;
    h_section("type and ftype tables");
    t = ggml_type_lookup(12); CHECK(t && t->block_size == 256 && t->type_size == 144);
    t = ggml_type_lookup(8);  CHECK(t && t->block_size == 32 && t->type_size == 34);
    t = ggml_type_lookup(14); CHECK(t && t->block_size == 256 && t->type_size == 210);
    t = ggml_type_lookup(40); CHECK(t && t->block_size == 64 && t->type_size == 36);
    t = ggml_type_lookup(0);  CHECK(t && t->block_size == 1 && t->type_size == 4);
    CHECK(ggml_type_lookup(4) == NULL);
    CHECK(ggml_type_lookup(38) == NULL);
    CHECK(ggml_type_lookup(44) == NULL);
    CHECK(ggml_type_lookup(UINT32_MAX) == NULL);
    CHECK_STR(gguf_ftype_name(15), "Q4_K_M");
    CHECK_STR(gguf_ftype_name(7), "Q8_0");
    CHECK_STR(gguf_ftype_name(10), "Q2_K");
    CHECK_STR(gguf_ftype_name(42), "F8_E4M3");
    CHECK_STR(gguf_ftype_name(1024), "GUESSED");
    CHECK(gguf_ftype_name(4) == NULL);
    CHECK(gguf_ftype_name(43) == NULL);
    CHECK_STR(gguf_status_code(GGUF_ERR_LIMIT), "LIMIT_EXCEEDED");
    CHECK_STR(gguf_value_type_name(GGUF_TYPE_FLOAT64), "float64");
}

void test_gguf_parser(const char *tmp_dir)
{
    printf("gguf_parser\n");
    t_minimal();
    t_fixture();
    t_value_types();
    t_arrays();
    t_header_rejects();
    t_kv_rejects();
    t_tensor_rejects();
    t_length_abuse();
    t_truncation_sweep();
    t_mutation_fuzz();
    t_file_backend(tmp_dir);
    t_tables();
}
