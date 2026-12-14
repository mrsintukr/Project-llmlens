/*
 * harness.h - tiny test framework and a builder for synthetic GGUF bytes.
 *
 * Tests never need a real model: gbuf writes GGUF structures byte by byte
 * (little-endian), exactly as a converter would.
 */
#ifndef LLMLENS_TEST_HARNESS_H
#define LLMLENS_TEST_HARNESS_H

#include "gguf_parser.h"

#include <stddef.h>
#include <stdint.h>

/* ---- assertions: record the failure and keep going ---- */
extern int h_checks;
extern int h_failures;

void h_check(int ok, const char *expr, const char *file, int line);
void h_check_u64(uint64_t a, uint64_t b, const char *ea, const char *eb,
                 const char *file, int line);
void h_check_str(const char *a, const char *b, const char *ea, const char *file, int line);
void h_check_status(gguf_status got, gguf_status want, const gguf_error *err,
                    const char *file, int line);
void h_section(const char *name);

#define CHECK(c) h_check((c) != 0, #c, __FILE__, __LINE__)
#define CHECK_EQ_U64(a, b) h_check_u64((uint64_t)(a), (uint64_t)(b), #a, #b, __FILE__, __LINE__)
#define CHECK_STR(a, b) h_check_str((a), (b), #a, __FILE__, __LINE__)
#define CHECK_STATUS(got, want, err) h_check_status((got), (want), (err), __FILE__, __LINE__)

/* ---- GGUF byte builder ---- */
typedef struct {
    uint8_t *data;
    size_t len;
    size_t cap;
} gbuf;

void gb_init(gbuf *g);
void gb_free(gbuf *g);
void gb_bytes(gbuf *g, const void *p, size_t n);
void gb_zeros(gbuf *g, size_t n);
void gb_u8(gbuf *g, uint8_t v);
void gb_u16(gbuf *g, uint16_t v);
void gb_u32(gbuf *g, uint32_t v);
void gb_u64(gbuf *g, uint64_t v);
void gb_f32(gbuf *g, float v);
void gb_f64(gbuf *g, double v);
void gb_str(gbuf *g, const char *s);              /* u64 length + bytes */
void gb_strn(gbuf *g, const char *s, size_t n);
void gb_pad_to(gbuf *g, size_t align);            /* zero-pad len to a multiple */
void gb_patch_u64(gbuf *g, size_t at, uint64_t v);

void gb_header(gbuf *g, uint32_t version, uint64_t n_tensors, uint64_t n_kv);
void gb_kv_u32(gbuf *g, const char *key, uint32_t v);
void gb_kv_i32(gbuf *g, const char *key, int32_t v);
void gb_kv_u64(gbuf *g, const char *key, uint64_t v);
void gb_kv_f32(gbuf *g, const char *key, float v);
void gb_kv_bool(gbuf *g, const char *key, int v);
void gb_kv_str(gbuf *g, const char *key, const char *v);
void gb_kv_arr_str(gbuf *g, const char *key, const char *const *items, size_t n);
void gb_kv_arr_u32(gbuf *g, const char *key, const uint32_t *items, size_t n);
void gb_tensor(gbuf *g, const char *name, uint32_t n_dims, const uint64_t *dims,
               uint32_t type, uint64_t offset);

/*
 * A Qwen2.5-3B-like file: real hyperparameters (36 layers, 16 heads,
 * 2 KV heads, n_embd 2048) but three tiny tensors (Q4_K, F32, Q6_K).
 * Returns positions: end of tensor infos, aligned data offset, full size.
 */
typedef struct {
    size_t infos_end;
    size_t data_offset;
    size_t full_size;
} fixture_layout;

void build_qwen2_fixture(gbuf *g, fixture_layout *lay);

/* Parse helpers for tests that build a header + KVs + tensors. */
gguf_status parse_gbuf(const gbuf *g, gguf_file *gf, gguf_error *err);

/* Test suites */
void test_gguf_parser(const char *tmp_dir);
void test_kv_math(void);
void test_json_writer(void);

#endif
