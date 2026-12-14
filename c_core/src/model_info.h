/*
 * model_info.h - turn raw GGUF metadata into the hyperparameters that
 * decide memory use, plus human-readable warnings about the estimate.
 */
#ifndef LLMLENS_MODEL_INFO_H
#define LLMLENS_MODEL_INFO_H

#include "gguf_parser.h"

#include <stdint.h>

typedef struct {
    int present;
    uint64_t value;
} opt_u64;

typedef struct {
    const char *architecture; /* borrowed from gguf_file; NULL if missing */
    const char *name;
    opt_u64 file_type;
    opt_u64 n_layers;
    opt_u64 n_heads;
    opt_u64 n_kv_heads;  /* resolved: head_count_kv or head_count */
    opt_u64 n_embd;
    opt_u64 max_ctx;
    opt_u64 head_dim_k;  /* resolved: key_length or n_embd / n_heads */
    opt_u64 head_dim_v;  /* resolved: value_length or n_embd / n_heads */
    int kv_computable;
    uint64_t kv_bytes_per_token; /* FP16; valid when kv_computable */
} model_info;

#define MI_MAX_WARNINGS 16
#define MI_WARNING_LEN 192

typedef struct {
    int count;
    char msg[MI_MAX_WARNINGS][MI_WARNING_LEN];
} warning_list;

void warn(warning_list *w, const char *fmt, ...)
#if defined(__GNUC__)
    __attribute__((format(printf, 2, 3)))
#endif
    ;

void model_info_extract(const gguf_file *gf, model_info *mi, warning_list *w);

#endif
