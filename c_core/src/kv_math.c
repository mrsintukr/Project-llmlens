/*
 * kv_math.c - see kv_math.h.
 *
 * Unsigned overflow in C is well defined (it wraps modulo 2^64), which is
 * exactly the problem: a wrapped size looks like a small valid number. So we
 * test before operating instead of detecting afterwards.
 */
#include "kv_math.h"

int u64_mul(uint64_t a, uint64_t b, uint64_t *out)
{
    if (a != 0 && b > UINT64_MAX / a) {
        return 1;
    }
    *out = a * b;
    return 0;
}

int u64_add(uint64_t a, uint64_t b, uint64_t *out)
{
    if (b > UINT64_MAX - a) {
        return 1;
    }
    *out = a + b;
    return 0;
}

int kv_bytes_per_token(uint64_t n_layers, uint64_t n_kv_heads,
                       uint64_t head_dim_k, uint64_t head_dim_v,
                       uint64_t bytes_per_elem, uint64_t *out)
{
    uint64_t dims, v;

    if (u64_add(head_dim_k, head_dim_v, &dims)) return 1;
    if (u64_mul(n_layers, n_kv_heads, &v)) return 1;
    if (u64_mul(v, dims, &v)) return 1;
    if (u64_mul(v, bytes_per_elem, &v)) return 1;
    *out = v;
    return 0;
}

int kv_cache_bytes(uint64_t bytes_per_token, uint64_t ctx, uint64_t *out)
{
    return u64_mul(bytes_per_token, ctx, out);
}

double bytes_to_mib(uint64_t bytes)
{
    return (double)bytes / 1048576.0;
}
