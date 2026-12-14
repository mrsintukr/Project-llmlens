/*
 * main.c - gguf-inspect CLI.
 *
 *   gguf-inspect [--ctx N[,N...]] [--metadata] [--help] [--version] <model.gguf>
 *
 * Success: one JSON report on stdout, exit 0.
 * Failure: nothing on stdout, one JSON error object on stderr, exit 1-5
 * (see the Exit Codes section of --help). The JSON layout is a data contract
 * with the Python profiler (schema_version 1); see .kiro/specs/gguf-inspect.
 */
#include "gguf_parser.h"
#include "json_writer.h"
#include "kv_math.h"
#include "model_info.h"

#include <errno.h>
#include <inttypes.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

#define TOOL_VERSION "0.1.0"
#define SCHEMA_VERSION 1
#define MAX_CTX_VALUES 32
#define MAX_CTX_VALUE ((uint64_t)1 << 32)

enum {
    EXIT_OK_ = 0,
    EXIT_USAGE = 1,
    EXIT_IO = 2,
    EXIT_INVALID = 3,
    EXIT_UNSUPPORTED = 4,
    EXIT_NOMEM = 5
};

static const char USAGE[] =
    "usage: gguf-inspect [--ctx N[,N...]] [--metadata] [--help] [--version] <model.gguf>\n"
    "\n"
    "Reads a GGUF (v2/v3) header without loading tensor data and prints JSON:\n"
    "architecture, quantization, weight size, and theoretical FP16 KV-cache size.\n"
    "\n"
    "Options:\n"
    "  --ctx LIST    comma-separated context lengths (default 2048,4096,8192,16384,32768)\n"
    "  --metadata    also print every metadata key (arrays as type + count)\n"
    "  --help        show this help\n"
    "  --version     show the version\n"
    "\n"
    "Exit codes: 0 ok, 1 usage, 2 I/O, 3 invalid/corrupt file,\n"
    "            4 unsupported GGUF feature, 5 out of memory.\n";

/* ------------------------------------------------------------------ */

static int print_error(const char *code, const char *message, int has_offset,
                       uint64_t offset, const char *path, int exit_code)
{
    json_writer w;
    jw_init(&w);
    jw_begin_object(&w);
    jw_key(&w, "error");
    jw_begin_object(&w);
    jw_key(&w, "code");
    jw_cstring(&w, code);
    jw_key(&w, "message");
    jw_cstring(&w, message);
    jw_key(&w, "offset");
    if (has_offset) jw_uint(&w, offset);
    else jw_null(&w);
    jw_key(&w, "path");
    jw_cstring(&w, path);
    jw_end_object(&w);
    jw_end_object(&w);
    if (jw_finish(&w) == 0) {
        fwrite(w.buf, 1, w.len, stderr);
    } else {
        fprintf(stderr, "{\"error\": {\"code\": \"%s\"}}\n", code);
    }
    jw_free(&w);
    return exit_code;
}

static int exit_code_for(gguf_status s)
{
    switch (s) {
    case GGUF_OK: return EXIT_OK_;
    case GGUF_ERR_IO: return EXIT_IO;
    case GGUF_ERR_BAD_MAGIC:
    case GGUF_ERR_TRUNCATED:
    case GGUF_ERR_CORRUPT:
    case GGUF_ERR_LIMIT: return EXIT_INVALID;
    case GGUF_ERR_UNSUPPORTED_VERSION:
    case GGUF_ERR_UNSUPPORTED_TENSOR_TYPE: return EXIT_UNSUPPORTED;
    case GGUF_ERR_NOMEM: return EXIT_NOMEM;
    }
    return EXIT_INVALID;
}

/*
 * Parse "512,2048,8192". strtoull accepts a leading '-' and silently wraps
 * ("-1" -> UINT64_MAX), so every token must start with a digit.
 */
static int parse_ctx_list(const char *s, uint64_t *out, int *n_out)
{
    int n = 0;
    const char *p = s;
    for (;;) {
        char *end;
        unsigned long long v;
        if (*p < '0' || *p > '9') return 1;
        if (n >= MAX_CTX_VALUES) return 1;
        errno = 0;
        v = strtoull(p, &end, 10);
        if (errno != 0 || v == 0 || (uint64_t)v > MAX_CTX_VALUE) return 1;
        out[n++] = (uint64_t)v;
        if (*end == '\0') break;
        if (*end != ',') return 1;
        p = end + 1;
    }
    *n_out = n;
    return 0;
}

/* ------------------------------------------------------------------ */

typedef struct {
    uint64_t tensors, params, bytes;
} type_totals;

static void write_metadata(json_writer *w, const gguf_file *gf)
{
    uint64_t i;
    jw_key(w, "metadata");
    jw_begin_object(w);
    for (i = 0; i < gf->kv_count; i++) {
        const gguf_kv *kv = &gf->kvs[i];
        jw_key(w, kv->key);
        jw_begin_object(w);
        jw_key(w, "type");
        jw_cstring(w, gguf_value_type_name(kv->type));
        switch (kv->type) {
        case GGUF_TYPE_UINT8: case GGUF_TYPE_UINT16:
        case GGUF_TYPE_UINT32: case GGUF_TYPE_UINT64:
            jw_key(w, "value");
            jw_uint(w, kv->v.u);
            break;
        case GGUF_TYPE_INT8: case GGUF_TYPE_INT16:
        case GGUF_TYPE_INT32: case GGUF_TYPE_INT64:
            jw_key(w, "value");
            jw_int(w, kv->v.i);
            break;
        case GGUF_TYPE_FLOAT32:
            jw_key(w, "value");
            jw_double(w, kv->v.f, -9); /* 9 significant digits round-trip a float */
            break;
        case GGUF_TYPE_FLOAT64:
            jw_key(w, "value");
            jw_double(w, kv->v.f, -17);
            break;
        case GGUF_TYPE_BOOL:
            jw_key(w, "value");
            jw_bool(w, kv->v.u != 0);
            break;
        case GGUF_TYPE_STRING:
            jw_key(w, "value");
            if (kv->v.str.omitted) {
                jw_null(w);
                jw_key(w, "length");
                jw_uint(w, kv->v.str.len);
                jw_key(w, "omitted");
                jw_bool(w, 1);
            } else {
                jw_string(w, kv->v.str.data, (size_t)kv->v.str.len);
            }
            break;
        case GGUF_TYPE_ARRAY:
            jw_key(w, "element_type");
            jw_cstring(w, gguf_value_type_name(kv->v.arr.elem_type));
            jw_key(w, "count");
            jw_uint(w, kv->v.arr.count);
            break;
        default:
            break;
        }
        jw_end_object(w);
    }
    jw_end_object(w);
}

static void opt_field(json_writer *w, const char *key, const opt_u64 *o)
{
    jw_key(w, key);
    if (o->present) jw_uint(w, o->value);
    else jw_null(w);
}

static void build_report(json_writer *w, const char *path, const gguf_file *gf,
                         const model_info *mi, warning_list *warns,
                         const uint64_t *ctx, int n_ctx, int with_metadata)
{
    type_totals by_type[GGML_TYPE_COUNT_KNOWN];
    uint32_t order[GGML_TYPE_COUNT_KNOWN];
    uint32_t n_order = 0, a, b;
    uint64_t total_bytes = 0, total_params = 0, i;
    int totals_ok = 1, complete;
    char qbuf[32];
    int k;

    /* ---- per-type weight totals ---- */
    memset(by_type, 0, sizeof(by_type));
    for (i = 0; i < gf->tensor_count; i++) {
        const gguf_tensor *t = &gf->tensors[i];
        type_totals *tt = &by_type[t->ggml_type]; /* type validated by parser */
        tt->tensors++;
        if (u64_add(tt->params, t->n_elements, &tt->params) ||
            u64_add(tt->bytes, t->n_bytes, &tt->bytes) ||
            u64_add(total_params, t->n_elements, &total_params) ||
            u64_add(total_bytes, t->n_bytes, &total_bytes)) {
            totals_ok = 0;
        }
    }
    if (!totals_ok) warn(warns, "weight totals overflow 64 bits; reported as null");
    for (a = 0; a < GGML_TYPE_COUNT_KNOWN; a++) {
        if (by_type[a].tensors > 0) order[n_order++] = a;
    }
    /* Insertion sort (at most 44 items): bytes descending, then type id. */
    for (a = 1; a < n_order; a++) {
        uint32_t x = order[a];
        b = a;
        while (b > 0 && by_type[order[b - 1]].bytes < by_type[x].bytes) {
            order[b] = order[b - 1];
            b--;
        }
        order[b] = x;
    }

    complete = gf->file_size >= gf->expected_size;
    if (!complete) {
        warn(warns, "file is truncated: tensor data needs %" PRIu64 " bytes but the file"
             " has %" PRIu64 " (incomplete download?)", gf->expected_size, gf->file_size);
    }

    jw_begin_object(w);
    jw_key(w, "schema_version");
    jw_uint(w, SCHEMA_VERSION);
    jw_key(w, "tool");
    jw_begin_object(w);
    jw_key(w, "name");
    jw_cstring(w, "gguf-inspect");
    jw_key(w, "version");
    jw_cstring(w, TOOL_VERSION);
    jw_end_object(w);

    /* ---- file ---- */
    jw_key(w, "file");
    jw_begin_object(w);
    jw_key(w, "path");
    jw_cstring(w, path);
    jw_key(w, "size_bytes");
    jw_uint(w, gf->file_size);
    jw_key(w, "gguf_version");
    jw_uint(w, gf->version);
    jw_key(w, "tensor_count");
    jw_uint(w, gf->tensor_count);
    jw_key(w, "metadata_kv_count");
    jw_uint(w, gf->kv_count);
    jw_key(w, "alignment");
    jw_uint(w, gf->alignment);
    jw_key(w, "tensor_data_offset");
    jw_uint(w, gf->data_offset);
    jw_key(w, "expected_size_bytes");
    jw_uint(w, gf->expected_size);
    jw_key(w, "tensor_data_complete");
    jw_bool(w, complete);
    jw_end_object(w);

    /* ---- model ---- */
    jw_key(w, "model");
    jw_begin_object(w);
    jw_key(w, "architecture");
    jw_cstring(w, mi->architecture);
    jw_key(w, "name");
    jw_cstring(w, mi->name);
    opt_field(w, "file_type", &mi->file_type);
    jw_key(w, "quantization");
    if (!mi->file_type.present) {
        jw_null(w);
    } else {
        const char *q = mi->file_type.value <= UINT32_MAX
                            ? gguf_ftype_name((uint32_t)mi->file_type.value) : NULL;
        if (q == NULL) {
            snprintf(qbuf, sizeof(qbuf), "unknown(%" PRIu64 ")", mi->file_type.value);
            q = qbuf;
        }
        jw_cstring(w, q);
    }
    opt_field(w, "n_layers", &mi->n_layers);
    opt_field(w, "n_heads", &mi->n_heads);
    opt_field(w, "n_kv_heads", &mi->n_kv_heads);
    opt_field(w, "n_embd", &mi->n_embd);
    opt_field(w, "head_dim_k", &mi->head_dim_k);
    opt_field(w, "head_dim_v", &mi->head_dim_v);
    opt_field(w, "max_ctx", &mi->max_ctx);
    jw_end_object(w);

    /* ---- weights ---- */
    jw_key(w, "weights");
    jw_begin_object(w);
    jw_key(w, "total_bytes");
    if (totals_ok) jw_uint(w, total_bytes); else jw_null(w);
    jw_key(w, "total_mib");
    if (totals_ok) jw_double(w, bytes_to_mib(total_bytes), 2); else jw_null(w);
    jw_key(w, "n_params");
    if (totals_ok) jw_uint(w, total_params); else jw_null(w);
    jw_key(w, "bits_per_weight");
    if (totals_ok && total_params > 0) {
        jw_double(w, (double)total_bytes * 8.0 / (double)total_params, 3);
    } else {
        jw_null(w);
    }
    jw_key(w, "by_type");
    jw_begin_array(w);
    for (a = 0; a < n_order; a++) {
        const type_totals *tt = &by_type[order[a]];
        jw_begin_object(w);
        jw_key(w, "type");
        jw_cstring(w, ggml_type_lookup(order[a])->name);
        jw_key(w, "tensors");
        jw_uint(w, tt->tensors);
        jw_key(w, "n_params");
        jw_uint(w, tt->params);
        jw_key(w, "bytes");
        jw_uint(w, tt->bytes);
        jw_end_object(w);
    }
    jw_end_array(w);
    jw_end_object(w);

    /* ---- KV cache ----
     * Theoretical lower bound: weights + FP16 K/V for every context token.
     * Real runtimes add compute buffers and CUDA context on top. */
    jw_key(w, "kv_cache");
    if (!mi->kv_computable) {
        jw_null(w);
    } else {
        jw_begin_object(w);
        jw_key(w, "dtype");
        jw_cstring(w, "f16");
        jw_key(w, "bytes_per_token");
        jw_uint(w, mi->kv_bytes_per_token);
        jw_key(w, "contexts");
        jw_begin_array(w);
        for (k = 0; k < n_ctx; k++) {
            uint64_t kvb, total;
            int kv_ok = !kv_cache_bytes(mi->kv_bytes_per_token, ctx[k], &kvb);
            int tot_ok = kv_ok && totals_ok && !u64_add(total_bytes, kvb, &total);
            jw_begin_object(w);
            jw_key(w, "context_length");
            jw_uint(w, ctx[k]);
            jw_key(w, "kv_bytes");
            if (kv_ok) jw_uint(w, kvb); else jw_null(w);
            jw_key(w, "kv_mib");
            if (kv_ok) jw_double(w, bytes_to_mib(kvb), 2); else jw_null(w);
            jw_key(w, "weights_plus_kv_bytes");
            if (tot_ok) jw_uint(w, total); else jw_null(w);
            jw_key(w, "weights_plus_kv_mib");
            if (tot_ok) jw_double(w, bytes_to_mib(total), 2); else jw_null(w);
            jw_key(w, "exceeds_model_max");
            if (mi->max_ctx.present) jw_bool(w, ctx[k] > mi->max_ctx.value);
            else jw_null(w);
            jw_end_object(w);
        }
        jw_end_array(w);
        jw_end_object(w);
    }

    /* ---- warnings (written last so build_report's own warnings appear) ---- */
    jw_key(w, "warnings");
    jw_begin_array(w);
    for (k = 0; k < warns->count; k++) jw_cstring(w, warns->msg[k]);
    jw_end_array(w);

    if (with_metadata) write_metadata(w, gf);
    jw_end_object(w);
}

/* ------------------------------------------------------------------ */

int main(int argc, char **argv)
{
    static const uint64_t DEFAULT_CTX[] = {2048, 4096, 8192, 16384, 32768};
    uint64_t ctx[MAX_CTX_VALUES];
    int n_ctx = 5, with_metadata = 0, i, rc;
    const char *path = NULL;
    gguf_file gf;
    gguf_error err;
    gguf_status st;
    model_info mi;
    warning_list warns;
    json_writer w;

    memcpy(ctx, DEFAULT_CTX, sizeof(DEFAULT_CTX));

    for (i = 1; i < argc; i++) {
        const char *a = argv[i];
        if (strcmp(a, "--help") == 0 || strcmp(a, "-h") == 0) {
            fputs(USAGE, stdout);
            return EXIT_OK_;
        } else if (strcmp(a, "--version") == 0) {
            printf("gguf-inspect %s\n", TOOL_VERSION);
            return EXIT_OK_;
        } else if (strcmp(a, "--metadata") == 0) {
            with_metadata = 1;
        } else if (strcmp(a, "--ctx") == 0) {
            if (i + 1 >= argc) {
                return print_error("USAGE", "--ctx needs a value", 0, 0, NULL, EXIT_USAGE);
            }
            if (parse_ctx_list(argv[++i], ctx, &n_ctx)) {
                return print_error("USAGE", "--ctx must be 1-32 comma-separated integers"
                                   " between 1 and 4294967296", 0, 0, NULL, EXIT_USAGE);
            }
        } else if (a[0] == '-' && a[1] != '\0') {
            return print_error("USAGE", "unknown option (see --help)", 0, 0, NULL,
                               EXIT_USAGE);
        } else if (path != NULL) {
            return print_error("USAGE", "exactly one file path expected", 0, 0, NULL,
                               EXIT_USAGE);
        } else {
            path = a;
        }
    }
    if (path == NULL) {
        return print_error("USAGE", "missing file path (see --help)", 0, 0, NULL,
                           EXIT_USAGE);
    }

    st = gguf_parse_file(path, &gf, &err);
    if (st != GGUF_OK) {
        return print_error(gguf_status_code(st), err.message, err.has_offset, err.offset,
                           path, exit_code_for(st));
    }

    memset(&warns, 0, sizeof(warns));
    model_info_extract(&gf, &mi, &warns);

    jw_init(&w);
    build_report(&w, path, &gf, &mi, &warns, ctx, n_ctx, with_metadata);
    if (jw_finish(&w) != 0) {
        jw_free(&w);
        gguf_free(&gf);
        return print_error("OUT_OF_MEMORY", "could not build the JSON report", 0, 0, path,
                           EXIT_NOMEM);
    }
    rc = EXIT_OK_;
    if (fwrite(w.buf, 1, w.len, stdout) != w.len || fflush(stdout) != 0 ||
        ferror(stdout)) {
        rc = print_error("IO_ERROR", "failed to write to stdout", 0, 0, path, EXIT_IO);
    }
    jw_free(&w);
    gguf_free(&gf);
    return rc;
}
