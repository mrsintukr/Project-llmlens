/*
 * model_info.c - see model_info.h.
 *
 * Defaults mirror llama.cpp (src/llama-model.cpp):
 *   n_head_kv     = head_count_kv, else head_count      (no GQA)
 *   n_embd_head_k = key_length,    else n_embd / n_head
 *   n_embd_head_v = value_length,  else n_embd / n_head
 * Explicit key/value lengths matter for models like Gemma-2, where the head
 * size (256) is not n_embd / n_head (2304 / 8 = 288).
 */
#include "model_info.h"
#include "kv_math.h"

#include <inttypes.h>
#include <stdarg.h>
#include <stdio.h>
#include <string.h>

void warn(warning_list *w, const char *fmt, ...)
{
    va_list ap;
    if (w->count >= MI_MAX_WARNINGS) return;
    if (w->count == MI_MAX_WARNINGS - 1) {
        snprintf(w->msg[w->count++], MI_WARNING_LEN, "further warnings omitted");
        return;
    }
    va_start(ap, fmt);
    vsnprintf(w->msg[w->count++], MI_WARNING_LEN, fmt, ap);
    va_end(ap);
}

typedef enum { GU_MISSING, GU_OK, GU_WRONG_TYPE, GU_ARRAY, GU_NEGATIVE } get_result;

/* Accept any integer type with a non-negative value. */
static get_result get_uint(const gguf_kv *kv, uint64_t *out)
{
    if (kv == NULL) return GU_MISSING;
    switch (kv->type) {
    case GGUF_TYPE_UINT8: case GGUF_TYPE_UINT16:
    case GGUF_TYPE_UINT32: case GGUF_TYPE_UINT64:
        *out = kv->v.u;
        return GU_OK;
    case GGUF_TYPE_INT8: case GGUF_TYPE_INT16:
    case GGUF_TYPE_INT32: case GGUF_TYPE_INT64:
        if (kv->v.i < 0) return GU_NEGATIVE;
        *out = (uint64_t)kv->v.i;
        return GU_OK;
    case GGUF_TYPE_ARRAY:
        return GU_ARRAY;
    default:
        return GU_WRONG_TYPE;
    }
}

static const char *get_string(const gguf_file *gf, const char *key)
{
    const gguf_kv *kv = gguf_find(gf, key);
    if (kv == NULL || kv->type != GGUF_TYPE_STRING || kv->v.str.data == NULL) return NULL;
    return kv->v.str.data;
}

/* Builds "<arch>.<suffix>"; returns NULL if it would not fit. */
static const char *arch_key(char *buf, size_t n, const char *arch, const char *suffix)
{
    int k = snprintf(buf, n, "%s.%s", arch, suffix);
    if (k < 0 || (size_t)k >= n) return NULL;
    return buf;
}

/* gguf_find that tolerates a NULL key (from an over-long arch_key). */
static const gguf_kv *find_opt(const gguf_file *gf, const char *key)
{
    return key ? gguf_find(gf, key) : NULL;
}

/* Reads an integer field into *o. Returns the raw result so callers can
 * react to arrays. Warns about wrong types (field stays absent). */
static get_result read_field(const gguf_file *gf, const char *key, opt_u64 *o,
                             warning_list *w, int allow_array_silently)
{
    const gguf_kv *kv = find_opt(gf, key);
    uint64_t v = 0;
    get_result r = get_uint(kv, &v);
    o->present = 0;
    o->value = 0;
    switch (r) {
    case GU_OK:
        o->present = 1;
        o->value = v;
        break;
    case GU_WRONG_TYPE:
        warn(w, "%s has type %s, expected an integer; ignored", key,
             gguf_value_type_name(kv->type));
        break;
    case GU_NEGATIVE:
        warn(w, "%s is negative (%" PRId64 "); ignored", key, kv->v.i);
        break;
    case GU_ARRAY:
        if (!allow_array_silently) warn(w, "%s is an array, expected an integer; ignored", key);
        break;
    case GU_MISSING:
        break;
    }
    return r;
}

static int has_prefix_key(const gguf_file *gf, const char *prefix)
{
    uint64_t i;
    size_t n = strlen(prefix);
    for (i = 0; i < gf->kv_count; i++) {
        if (strncmp(gf->kvs[i].key, prefix, n) == 0) return 1;
    }
    return 0;
}

/* Resolve one head dimension: explicit length, else n_embd / n_heads. */
static int resolve_head_dim(const gguf_file *gf, const char *key, const model_info *mi,
                            opt_u64 *out, int *warned, warning_list *w)
{
    /* *warned bit flags keep the K and V passes from repeating a warning. */
    if (read_field(gf, key, out, w, 0) == GU_OK) return 1;
    if (!mi->n_embd.present || !mi->n_heads.present) {
        if (!(*warned & 1)) {
            warn(w, "cannot derive head size: embedding_length or attention.head_count"
                 " missing");
        }
        *warned |= 1;
        return 0;
    }
    if (mi->n_heads.value == 0) {
        if (!(*warned & 2)) warn(w, "attention.head_count is 0; cannot derive head size");
        *warned |= 2;
        return 0;
    }
    if (mi->n_embd.value % mi->n_heads.value != 0 && !(*warned & 4)) {
        warn(w, "embedding_length %" PRIu64 " is not divisible by head_count %" PRIu64
             "; head size rounded down", mi->n_embd.value, mi->n_heads.value);
        *warned |= 4;
    }
    out->present = 1;
    out->value = mi->n_embd.value / mi->n_heads.value;
    return 1;
}

void model_info_extract(const gguf_file *gf, model_info *mi, warning_list *w)
{
    char kb[256];
    const char *arch;
    const gguf_kv *split;
    uint64_t split_count;
    get_result r_heads, r_kv;
    int per_layer = 0, div_warned = 0, ok_k, ok_v;

    memset(mi, 0, sizeof(*mi));
    mi->name = get_string(gf, "general.name");
    read_field(gf, "general.file_type", &mi->file_type, w, 0);

    split = gguf_find(gf, "split.count");
    if (get_uint(split, &split_count) == GU_OK && split_count > 1) {
        warn(w, "split model (%" PRIu64 " shards): weight totals cover this shard only",
             split_count);
    }

    arch = get_string(gf, "general.architecture");
    mi->architecture = arch;
    if (arch == NULL) {
        warn(w, "general.architecture missing: not a model file (adapter or vocab-only?);"
             " KV cache not computed");
        return;
    }

    read_field(gf, arch_key(kb, sizeof kb, arch, "block_count"), &mi->n_layers, w, 0);
    read_field(gf, arch_key(kb, sizeof kb, arch, "embedding_length"), &mi->n_embd, w, 0);
    read_field(gf, arch_key(kb, sizeof kb, arch, "context_length"), &mi->max_ctx, w, 0);
    r_heads = read_field(gf, arch_key(kb, sizeof kb, arch, "attention.head_count"),
                         &mi->n_heads, w, 1);
    r_kv = read_field(gf, arch_key(kb, sizeof kb, arch, "attention.head_count_kv"),
                      &mi->n_kv_heads, w, 1);

    /* Architecture features the simple full-attention formula ignores. */
    if (find_opt(gf, arch_key(kb, sizeof kb, arch, "attention.sliding_window"))) {
        warn(w, "model uses sliding-window attention on some layers; runtimes with a"
             " window-sized cache need less KV memory than this estimate");
    }
    if (find_opt(gf, arch_key(kb, sizeof kb, arch, "attention.kv_lora_rank"))) {
        warn(w, "model uses multi-head latent attention (MLA); the real KV cache is much"
             " smaller than this estimate");
    }
    if (arch_key(kb, sizeof kb, arch, "ssm.") && has_prefix_key(gf, kb)) {
        warn(w, "hybrid/state-space model: layers without attention need no KV cache,"
             " so this estimate is too high");
    }

    if (r_heads == GU_ARRAY || r_kv == GU_ARRAY) {
        per_layer = 1;
        warn(w, "per-layer attention head counts (arrays) are not supported in V1;"
             " KV cache not computed");
    }

    /* Head dimensions are reported even when the KV estimate is skipped. */
    ok_k = resolve_head_dim(gf, arch_key(kb, sizeof kb, arch, "attention.key_length"),
                            mi, &mi->head_dim_k, &div_warned, w);
    ok_v = resolve_head_dim(gf, arch_key(kb, sizeof kb, arch, "attention.value_length"),
                            mi, &mi->head_dim_v, &div_warned, w);

    if (per_layer) return;

    if (!mi->n_kv_heads.present && r_kv == GU_MISSING && mi->n_heads.present) {
        mi->n_kv_heads = mi->n_heads;
        warn(w, "attention.head_count_kv missing; assuming no grouped-query attention"
             " (n_kv_heads = n_heads)");
    }

    if (!mi->n_layers.present) {
        warn(w, "%s.block_count missing; KV cache not computed", arch);
        return;
    }
    if (!mi->n_kv_heads.present) {
        warn(w, "attention head counts missing; KV cache not computed");
        return;
    }
    if (!ok_k || !ok_v) {
        warn(w, "head size unknown; KV cache not computed");
        return;
    }
    if (kv_bytes_per_token(mi->n_layers.value, mi->n_kv_heads.value,
                           mi->head_dim_k.value, mi->head_dim_v.value,
                           KV_F16_BYTES, &mi->kv_bytes_per_token)) {
        warn(w, "KV cache size overflows 64 bits; KV cache not computed");
        return;
    }
    mi->kv_computable = 1;
}
