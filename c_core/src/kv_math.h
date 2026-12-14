/*
 * kv_math.h - overflow-checked arithmetic for theoretical memory estimates.
 *
 * Every input here ultimately comes from an untrusted file, so every
 * multiply and add is checked. Functions return 0 on success and 1 on
 * overflow; on overflow *out is left unchanged.
 */
#ifndef LLMLENS_KV_MATH_H
#define LLMLENS_KV_MATH_H

#include <stdint.h>

/* Bytes per element of an FP16 KV cache (llama.cpp / Ollama default). */
#define KV_F16_BYTES 2u

int u64_mul(uint64_t a, uint64_t b, uint64_t *out);
int u64_add(uint64_t a, uint64_t b, uint64_t *out);

/*
 * KV-cache bytes needed for ONE token of context:
 *   n_layers * n_kv_heads * (head_dim_k + head_dim_v) * bytes_per_elem
 *
 * Each attention layer stores one key vector (head_dim_k values) and one
 * value vector (head_dim_v values) per KV head for every token, so later
 * tokens can attend back to it.
 */
int kv_bytes_per_token(uint64_t n_layers, uint64_t n_kv_heads,
                       uint64_t head_dim_k, uint64_t head_dim_v,
                       uint64_t bytes_per_elem, uint64_t *out);

/* KV-cache bytes for a context of `ctx` tokens (memory grows linearly). */
int kv_cache_bytes(uint64_t bytes_per_token, uint64_t ctx, uint64_t *out);

/* 1 MiB = 1,048,576 bytes, the unit nvidia-smi reports. */
double bytes_to_mib(uint64_t bytes);

#endif
