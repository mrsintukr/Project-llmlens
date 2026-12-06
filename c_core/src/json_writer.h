/*
 * json_writer.h - minimal pretty-printing JSON writer into a memory buffer.
 *
 * Output is built in memory so that (a) tests can compare exact strings and
 * (b) main.c can print nothing to stdout when an error happens midway.
 *
 * Errors (out of memory, nesting too deep) are sticky: once `failed` is set,
 * further calls do nothing. Check it once at the end.
 */
#ifndef LLMLENS_JSON_WRITER_H
#define LLMLENS_JSON_WRITER_H

#include <stddef.h>
#include <stdint.h>

#define JW_MAX_DEPTH 32

typedef struct {
    char *buf;
    size_t len;
    size_t cap;
    int depth;
    unsigned char has_items[JW_MAX_DEPTH + 1]; /* per level: comma needed? */
    int after_key;                             /* next value follows "key": */
    int failed;
} json_writer;

void jw_init(json_writer *w);
void jw_free(json_writer *w);

void jw_begin_object(json_writer *w);
void jw_end_object(json_writer *w);
void jw_begin_array(json_writer *w);
void jw_end_array(json_writer *w);

void jw_key(json_writer *w, const char *key);
void jw_string(json_writer *w, const char *s, size_t len);
void jw_cstring(json_writer *w, const char *s); /* NULL -> null */
void jw_uint(json_writer *w, uint64_t v);
void jw_int(json_writer *w, int64_t v);
void jw_double(json_writer *w, double v, int decimals); /* NaN/Inf -> null */
void jw_bool(json_writer *w, int v);
void jw_null(json_writer *w);

/* Appends a final newline. Returns 0 if the writer never failed. */
int jw_finish(json_writer *w);

#endif
