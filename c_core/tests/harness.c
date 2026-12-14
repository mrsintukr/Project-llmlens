/* harness.c - see harness.h. */
#include "harness.h"

#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

int h_checks = 0;
int h_failures = 0;

void h_section(const char *name)
{
    printf("  %s\n", name);
}

void h_check(int ok, const char *expr, const char *file, int line)
{
    h_checks++;
    if (!ok) {
        h_failures++;
        printf("    FAIL %s:%d: %s\n", file, line, expr);
    }
}

void h_check_u64(uint64_t a, uint64_t b, const char *ea, const char *eb,
                 const char *file, int line)
{
    h_checks++;
    if (a != b) {
        h_failures++;
        printf("    FAIL %s:%d: %s == %s (%" PRIu64 " != %" PRIu64 ")\n",
               file, line, ea, eb, a, b);
    }
}

void h_check_str(const char *a, const char *b, const char *ea, const char *file, int line)
{
    h_checks++;
    if (a == NULL || b == NULL ? a != b : strcmp(a, b) != 0) {
        h_failures++;
        printf("    FAIL %s:%d: %s\n      got:      %s\n      expected: %s\n",
               file, line, ea, a ? a : "(null)", b ? b : "(null)");
    }
}

void h_check_status(gguf_status got, gguf_status want, const gguf_error *err,
                    const char *file, int line)
{
    h_checks++;
    if (got != want) {
        h_failures++;
        printf("    FAIL %s:%d: status %s, expected %s (%s)\n", file, line,
               gguf_status_code(got), gguf_status_code(want), err ? err->message : "");
    }
}

/* ------------------------------------------------------------------ */

void gb_init(gbuf *g) { memset(g, 0, sizeof(*g)); }

void gb_free(gbuf *g)
{
    free(g->data);
    memset(g, 0, sizeof(*g));
}

void gb_bytes(gbuf *g, const void *p, size_t n)
{
    if (g->len + n > g->cap) {
        size_t cap = g->cap ? g->cap : 256;
        while (cap < g->len + n) cap *= 2;
        g->data = (uint8_t *)realloc(g->data, cap);
        if (g->data == NULL) {
            fprintf(stderr, "test harness: out of memory\n");
            exit(2);
        }
        g->cap = cap;
    }
    if (n > 0) memcpy(g->data + g->len, p, n);
    g->len += n;
}

void gb_zeros(gbuf *g, size_t n)
{
    static const uint8_t z[64] = {0};
    while (n > 0) {
        size_t k = n < sizeof(z) ? n : sizeof(z);
        gb_bytes(g, z, k);
        n -= k;
    }
}

static void gb_le(gbuf *g, uint64_t v, unsigned n)
{
    uint8_t b[8];
    unsigned k;
    for (k = 0; k < n; k++) b[k] = (uint8_t)(v >> (8u * k));
    gb_bytes(g, b, n);
}

void gb_u8(gbuf *g, uint8_t v) { gb_le(g, v, 1); }
void gb_u16(gbuf *g, uint16_t v) { gb_le(g, v, 2); }
void gb_u32(gbuf *g, uint32_t v) { gb_le(g, v, 4); }
void gb_u64(gbuf *g, uint64_t v) { gb_le(g, v, 8); }

void gb_f32(gbuf *g, float v)
{
    uint32_t bits;
    memcpy(&bits, &v, 4);
    gb_u32(g, bits);
}

void gb_f64(gbuf *g, double v)
{
    uint64_t bits;
    memcpy(&bits, &v, 8);
    gb_u64(g, bits);
}

void gb_strn(gbuf *g, const char *s, size_t n)
{
    gb_u64(g, n);
    gb_bytes(g, s, n);
}

void gb_str(gbuf *g, const char *s) { gb_strn(g, s, strlen(s)); }

void gb_pad_to(gbuf *g, size_t align)
{
    size_t rem = g->len % align;
    if (rem) gb_zeros(g, align - rem);
}

void gb_patch_u64(gbuf *g, size_t at, uint64_t v)
{
    unsigned k;
    for (k = 0; k < 8; k++) g->data[at + k] = (uint8_t)(v >> (8u * k));
}

void gb_header(gbuf *g, uint32_t version, uint64_t n_tensors, uint64_t n_kv)
{
    gb_bytes(g, "GGUF", 4);
    gb_u32(g, version);
    gb_u64(g, n_tensors);
    gb_u64(g, n_kv);
}

void gb_kv_u32(gbuf *g, const char *key, uint32_t v)
{
    gb_str(g, key); gb_u32(g, GGUF_TYPE_UINT32); gb_u32(g, v);
}

void gb_kv_i32(gbuf *g, const char *key, int32_t v)
{
    gb_str(g, key); gb_u32(g, GGUF_TYPE_INT32); gb_u32(g, (uint32_t)v);
}

void gb_kv_u64(gbuf *g, const char *key, uint64_t v)
{
    gb_str(g, key); gb_u32(g, GGUF_TYPE_UINT64); gb_u64(g, v);
}

void gb_kv_f32(gbuf *g, const char *key, float v)
{
    gb_str(g, key); gb_u32(g, GGUF_TYPE_FLOAT32); gb_f32(g, v);
}

void gb_kv_bool(gbuf *g, const char *key, int v)
{
    gb_str(g, key); gb_u32(g, GGUF_TYPE_BOOL); gb_u8(g, (uint8_t)(v ? 1 : 0));
}

void gb_kv_str(gbuf *g, const char *key, const char *v)
{
    gb_str(g, key); gb_u32(g, GGUF_TYPE_STRING); gb_str(g, v);
}

void gb_kv_arr_str(gbuf *g, const char *key, const char *const *items, size_t n)
{
    size_t i;
    gb_str(g, key);
    gb_u32(g, GGUF_TYPE_ARRAY);
    gb_u32(g, GGUF_TYPE_STRING);
    gb_u64(g, n);
    for (i = 0; i < n; i++) gb_str(g, items[i]);
}

void gb_kv_arr_u32(gbuf *g, const char *key, const uint32_t *items, size_t n)
{
    size_t i;
    gb_str(g, key);
    gb_u32(g, GGUF_TYPE_ARRAY);
    gb_u32(g, GGUF_TYPE_UINT32);
    gb_u64(g, n);
    for (i = 0; i < n; i++) gb_u32(g, items[i]);
}

void gb_tensor(gbuf *g, const char *name, uint32_t n_dims, const uint64_t *dims,
               uint32_t type, uint64_t offset)
{
    uint32_t i;
    gb_str(g, name);
    gb_u32(g, n_dims);
    for (i = 0; i < n_dims; i++) gb_u64(g, dims[i]);
    gb_u32(g, type);
    gb_u64(g, offset);
}

void build_qwen2_fixture(gbuf *g, fixture_layout *lay)
{
    static const char *const tokens[] = {"a", "bb", "<|im_end|>"};
    static const uint32_t token_types[] = {1, 1, 3};
    const uint64_t emb[2] = {256, 4};   /* Q4_K: 4 blocks x 144 B = 576 B */
    const uint64_t norm[1] = {256};     /* F32: 1024 B */
    const uint64_t out[2] = {256, 2};   /* Q6_K: 2 blocks x 210 B = 420 B */

    gb_init(g);
    gb_header(g, 3, 3, 13);
    gb_kv_str(g, "general.architecture", "qwen2");
    gb_kv_str(g, "general.name", "Qwen2.5 3B Instruct");
    gb_kv_u32(g, "general.file_type", 15);
    gb_kv_u32(g, "general.alignment", 32);
    gb_kv_u32(g, "qwen2.block_count", 36);
    gb_kv_u32(g, "qwen2.context_length", 32768);
    gb_kv_u32(g, "qwen2.embedding_length", 2048);
    gb_kv_u32(g, "qwen2.attention.head_count", 16);
    gb_kv_u32(g, "qwen2.attention.head_count_kv", 2);
    gb_kv_f32(g, "qwen2.rope.freq_base", 1000000.0f);
    gb_kv_arr_str(g, "tokenizer.ggml.tokens", tokens, 3);
    gb_kv_arr_u32(g, "tokenizer.ggml.token_type", token_types, 3);
    gb_kv_bool(g, "tokenizer.ggml.add_bos_token", 0);

    gb_tensor(g, "token_embd.weight", 2, emb, 12, 0);
    gb_tensor(g, "blk.0.attn_norm.weight", 1, norm, 0, 576);
    gb_tensor(g, "output.weight", 2, out, 14, 1600);
    lay->infos_end = g->len;
    gb_pad_to(g, 32);
    lay->data_offset = g->len;
    gb_zeros(g, 1600 + 420);
    lay->full_size = g->len;
}

gguf_status parse_gbuf(const gbuf *g, gguf_file *gf, gguf_error *err)
{
    return gguf_parse_buffer(g->data, g->len, gf, err);
}
