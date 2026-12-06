/* test_kv_math.c - kv_math arithmetic and model_info extraction. */
#include "harness.h"
#include "kv_math.h"
#include "model_info.h"

#include <stdio.h>
#include <string.h>

static int has_warning(const warning_list *w, const char *needle)
{
    int i;
    for (i = 0; i < w->count; i++) {
        if (strstr(w->msg[i], needle) != NULL) return 1;
    }
    return 0;
}

static void t_checked_math(void)
{
    uint64_t v = 7;
    h_section("checked u64 math");
    CHECK(u64_mul(UINT64_MAX, 1, &v) == 0 && v == UINT64_MAX);
    CHECK(u64_mul(0, UINT64_MAX, &v) == 0 && v == 0);
    CHECK(u64_mul((uint64_t)1 << 32, (uint64_t)1 << 31, &v) == 0 && v == (uint64_t)1 << 63);
    v = 7;
    CHECK(u64_mul((uint64_t)1 << 32, (uint64_t)1 << 32, &v) == 1 && v == 7);
    CHECK(u64_add(UINT64_MAX, 0, &v) == 0 && v == UINT64_MAX);
    CHECK(u64_add(UINT64_MAX, 1, &v) == 1);
    CHECK(u64_add(1, UINT64_MAX, &v) == 1);
}

static void t_kv_formula(void)
{
    uint64_t bpt = 0, b = 0;
    h_section("KV-cache formula");
    /* Qwen2.5-3B: 36 layers, 2 KV heads, head dim 128. */
    CHECK(kv_bytes_per_token(36, 2, 128, 128, KV_F16_BYTES, &bpt) == 0);
    CHECK_EQ_U64(bpt, 36864);
    CHECK(kv_cache_bytes(bpt, 2048, &b) == 0);
    CHECK_EQ_U64(b, 75497472);
    CHECK(bytes_to_mib(b) == 72.0);
    CHECK(kv_cache_bytes(bpt, 32768, &b) == 0);
    CHECK(bytes_to_mib(b) == 1152.0);
    /* Llama-3.2-3B: 28 layers, 8 KV heads, head dim 128. */
    CHECK(kv_bytes_per_token(28, 8, 128, 128, KV_F16_BYTES, &bpt) == 0);
    CHECK_EQ_U64(bpt, 114688);
    /* Same as PLAN's 2 * n_layers * n_kv_heads * head_dim * 2 when K == V. */
    CHECK_EQ_U64(bpt, 2ull * 28 * 8 * 128 * 2);
    CHECK(kv_bytes_per_token(UINT64_MAX, 2, 128, 128, 2, &bpt) == 1);
    CHECK(kv_bytes_per_token(1, 1, UINT64_MAX, 1, 2, &bpt) == 1);
    CHECK(kv_cache_bytes(UINT64_MAX, 2, &b) == 1);
}

/* Parse a gbuf and extract model info; returns 0 on parse failure. */
static int extract(gbuf *g, gguf_file *gf, model_info *mi, warning_list *w)
{
    gguf_error e;
    memset(w, 0, sizeof(*w));
    if (parse_gbuf(g, gf, &e) != GGUF_OK) {
        printf("    parse failed: %s\n", e.message);
        return 0;
    }
    model_info_extract(gf, mi, w);
    return 1;
}

static void t_qwen2(void)
{
    gbuf g;
    fixture_layout lay;
    gguf_file gf;
    model_info mi;
    warning_list w;

    h_section("model_info: Qwen2 fixture");
    build_qwen2_fixture(&g, &lay);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK_STR(mi.architecture, "qwen2");
    CHECK_STR(mi.name, "Qwen2.5 3B Instruct");
    CHECK(mi.file_type.present && mi.file_type.value == 15);
    CHECK(mi.n_layers.present && mi.n_layers.value == 36);
    CHECK(mi.n_heads.value == 16 && mi.n_kv_heads.value == 2 && mi.n_embd.value == 2048);
    CHECK(mi.head_dim_k.value == 128 && mi.head_dim_v.value == 128);
    CHECK(mi.max_ctx.present && mi.max_ctx.value == 32768);
    CHECK(mi.kv_computable);
    CHECK_EQ_U64(mi.kv_bytes_per_token, 36864);
    CHECK_EQ_U64(w.count, 0);
    gguf_free(&gf);
    gb_free(&g);
}

static void t_gemma2(void)
{
    gbuf g;
    gguf_file gf;
    model_info mi;
    warning_list w;

    h_section("model_info: Gemma-2 explicit key/value length + sliding window");
    gb_init(&g);
    gb_header(&g, 3, 0, 8);
    gb_kv_str(&g, "general.architecture", "gemma2");
    gb_kv_u32(&g, "gemma2.block_count", 26);
    gb_kv_u32(&g, "gemma2.embedding_length", 2304);
    gb_kv_u32(&g, "gemma2.attention.head_count", 8);
    gb_kv_u32(&g, "gemma2.attention.head_count_kv", 4);
    gb_kv_u32(&g, "gemma2.attention.key_length", 256);
    gb_kv_u32(&g, "gemma2.attention.value_length", 256);
    gb_kv_u32(&g, "gemma2.attention.sliding_window", 4096);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK_EQ_U64(mi.head_dim_k.value, 256); /* not 2304 / 8 = 288 */
    CHECK(mi.kv_computable);
    CHECK_EQ_U64(mi.kv_bytes_per_token, 26ull * 4 * 512 * 2);
    CHECK(has_warning(&w, "sliding-window"));
    CHECK(!has_warning(&w, "not divisible")); /* explicit lengths: no derivation */
    gguf_free(&gf);
    gb_free(&g);
}

static void t_defaults_and_edge_cases(void)
{
    static const uint32_t per_layer[2] = {4, 2};
    gbuf g;
    gguf_file gf;
    model_info mi;
    warning_list w;

    h_section("model_info: defaults, divide-by-zero, odd shapes");
    gb_init(&g); gb_header(&g, 3, 0, 4);
    gb_kv_str(&g, "general.architecture", "llama");
    gb_kv_u32(&g, "llama.block_count", 2);
    gb_kv_u32(&g, "llama.embedding_length", 64);
    gb_kv_u32(&g, "llama.attention.head_count", 4);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(mi.n_kv_heads.present && mi.n_kv_heads.value == 4);
    CHECK(has_warning(&w, "grouped-query"));
    CHECK(mi.kv_computable && mi.kv_bytes_per_token == 2ull * 4 * 32 * 2);
    CHECK(!mi.max_ctx.present && !mi.file_type.present && mi.name == NULL);
    gguf_free(&gf); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 5);
    gb_kv_str(&g, "general.architecture", "llama");
    gb_kv_u32(&g, "llama.block_count", 2);
    gb_kv_u32(&g, "llama.embedding_length", 64);
    gb_kv_u32(&g, "llama.attention.head_count", 0);
    gb_kv_u32(&g, "llama.attention.head_count_kv", 0);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(!mi.kv_computable);
    CHECK(has_warning(&w, "head_count is 0"));
    gguf_free(&gf); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 5);
    gb_kv_str(&g, "general.architecture", "odd");
    gb_kv_u32(&g, "odd.block_count", 1);
    gb_kv_u32(&g, "odd.embedding_length", 100);
    gb_kv_u32(&g, "odd.attention.head_count", 3);
    gb_kv_u32(&g, "odd.attention.head_count_kv", 1);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK_EQ_U64(mi.head_dim_k.value, 33);
    CHECK(has_warning(&w, "not divisible"));
    CHECK_EQ_U64(w.count, 1); /* warned once, not once per K and V */
    gguf_free(&gf); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 5);
    gb_kv_str(&g, "general.architecture", "openelm");
    gb_kv_u32(&g, "openelm.block_count", 2);
    gb_kv_u32(&g, "openelm.embedding_length", 64);
    gb_kv_arr_u32(&g, "openelm.attention.head_count", per_layer, 2);
    gb_kv_arr_u32(&g, "openelm.attention.head_count_kv", per_layer, 2);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(!mi.kv_computable);
    CHECK(has_warning(&w, "per-layer"));
    gguf_free(&gf); gb_free(&g);
}

static void t_warnings(void)
{
    gbuf g;
    gguf_file gf;
    model_info mi;
    warning_list w;

    h_section("model_info: MLA, SSM, split, missing and wrong-typed fields");
    gb_init(&g); gb_header(&g, 3, 0, 9);
    gb_kv_str(&g, "general.architecture", "deepseek2");
    gb_kv_u32(&g, "deepseek2.block_count", 27);
    gb_kv_u32(&g, "deepseek2.embedding_length", 2048);
    gb_kv_u32(&g, "deepseek2.attention.head_count", 16);
    gb_kv_u32(&g, "deepseek2.attention.head_count_kv", 16);
    gb_kv_u32(&g, "deepseek2.attention.kv_lora_rank", 512);
    gb_kv_u32(&g, "deepseek2.ssm.state_size", 16);
    gb_kv_u32(&g, "split.count", 3);
    gb_kv_u32(&g, "split.no", 0);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(mi.kv_computable);
    CHECK(has_warning(&w, "latent attention"));
    CHECK(has_warning(&w, "state-space"));
    CHECK(has_warning(&w, "3 shards"));
    gguf_free(&gf); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 1);
    gb_kv_u32(&g, "general.file_type", 7);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(mi.architecture == NULL && !mi.kv_computable);
    CHECK(mi.file_type.present && mi.file_type.value == 7);
    CHECK(has_warning(&w, "general.architecture missing"));
    gguf_free(&gf); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 4);
    gb_kv_str(&g, "general.architecture", "llama");
    gb_kv_str(&g, "llama.block_count", "36");
    gb_kv_i32(&g, "llama.attention.head_count", -4);
    gb_kv_f32(&g, "llama.context_length", 4096.0f);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(!mi.n_layers.present && !mi.n_heads.present && !mi.max_ctx.present);
    CHECK(has_warning(&w, "llama.block_count has type string"));
    CHECK(has_warning(&w, "negative"));
    CHECK(has_warning(&w, "llama.context_length has type float32"));
    CHECK(!mi.kv_computable);
    gguf_free(&gf); gb_free(&g);

    gb_init(&g); gb_header(&g, 3, 0, 4);
    gb_kv_str(&g, "general.architecture", "llama");
    gb_kv_u32(&g, "llama.embedding_length", 64);
    gb_kv_u32(&g, "llama.attention.head_count", 4);
    gb_kv_u32(&g, "llama.attention.head_count_kv", 4);
    CHECK(extract(&g, &gf, &mi, &w));
    CHECK(!mi.kv_computable);
    CHECK(has_warning(&w, "block_count missing"));
    gguf_free(&gf); gb_free(&g);
}

void test_kv_math(void)
{
    printf("kv_math + model_info\n");
    t_checked_math();
    t_kv_formula();
    t_qwen2();
    t_gemma2();
    t_defaults_and_edge_cases();
    t_warnings();
}
