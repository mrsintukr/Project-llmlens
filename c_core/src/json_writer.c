/*
 * json_writer.c - see json_writer.h.
 *
 * Strings from a GGUF file are untrusted bytes. JSON must be valid Unicode,
 * so we validate UTF-8 and replace every invalid byte with U+FFFD. Without
 * this, one bad byte in a model name would make Python's json.loads fail.
 */
#include "json_writer.h"

#include <inttypes.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>

void jw_init(json_writer *w)
{
    memset(w, 0, sizeof(*w));
}

void jw_free(json_writer *w)
{
    free(w->buf);
    memset(w, 0, sizeof(*w));
}

static void put(json_writer *w, const char *s, size_t n)
{
    if (w->failed) return;
    if (n > SIZE_MAX - w->len - 1) { w->failed = 1; return; }
    if (w->len + n + 1 > w->cap) {
        size_t cap = w->cap ? w->cap : 1024;
        char *nb;
        while (cap < w->len + n + 1) {
            if (cap > SIZE_MAX / 2) { w->failed = 1; return; }
            cap *= 2;
        }
        nb = (char *)realloc(w->buf, cap);
        if (nb == NULL) { w->failed = 1; return; }
        w->buf = nb;
        w->cap = cap;
    }
    memcpy(w->buf + w->len, s, n);
    w->len += n;
    w->buf[w->len] = '\0'; /* keep the buffer printable as a C string */
}

static void puts_(json_writer *w, const char *s) { put(w, s, strlen(s)); }

static void newline_indent(json_writer *w)
{
    int i;
    put(w, "\n", 1);
    for (i = 0; i < w->depth; i++) put(w, "  ", 2);
}

/* Called before every value and every key: writes ",\n<indent>" as needed. */
static void before_item(json_writer *w)
{
    if (w->after_key) { w->after_key = 0; return; }
    if (w->depth > 0) {
        if (w->has_items[w->depth]) put(w, ",", 1);
        w->has_items[w->depth] = 1;
        newline_indent(w);
    }
}

static void begin(json_writer *w, const char *open)
{
    before_item(w);
    if (w->depth >= JW_MAX_DEPTH) { w->failed = 1; return; }
    puts_(w, open);
    w->depth++;
    w->has_items[w->depth] = 0;
}

static void end(json_writer *w, const char *close)
{
    int had;
    if (w->depth <= 0) { w->failed = 1; return; }
    had = w->has_items[w->depth];
    w->depth--;
    if (had) newline_indent(w);
    puts_(w, close);
}

void jw_begin_object(json_writer *w) { begin(w, "{"); }
void jw_end_object(json_writer *w)   { end(w, "}"); }
void jw_begin_array(json_writer *w)  { begin(w, "["); }
void jw_end_array(json_writer *w)    { end(w, "]"); }

/*
 * Returns the length (2..4) of a valid UTF-8 sequence starting at p, or 0.
 * Rejects overlong encodings (e.g. C0 AF for '/'), UTF-16 surrogates
 * (D800-DFFF, never valid in UTF-8) and code points above U+10FFFF.
 */
static size_t utf8_seq_len(const unsigned char *p, size_t avail)
{
    unsigned char c = p[0];
    size_t n, k;
    uint32_t cp, min;

    if (c >= 0xC2 && c <= 0xDF)      { n = 2; cp = c & 0x1Fu; min = 0x80u; }
    else if (c >= 0xE0 && c <= 0xEF) { n = 3; cp = c & 0x0Fu; min = 0x800u; }
    else if (c >= 0xF0 && c <= 0xF4) { n = 4; cp = c & 0x07u; min = 0x10000u; }
    else return 0;

    if (avail < n) return 0;
    for (k = 1; k < n; k++) {
        if ((p[k] & 0xC0u) != 0x80u) return 0;
        cp = (cp << 6) | (uint32_t)(p[k] & 0x3Fu);
    }
    if (cp < min || cp > 0x10FFFFu) return 0;
    if (cp >= 0xD800u && cp <= 0xDFFFu) return 0;
    return n;
}

static void put_escaped(json_writer *w, const char *s, size_t len)
{
    const unsigned char *p = (const unsigned char *)s;
    size_t i = 0;
    char tmp[8];

    put(w, "\"", 1);
    while (i < len) {
        unsigned char c = p[i];
        if (c < 0x80) {
            switch (c) {
            case '"':  put(w, "\\\"", 2); break;
            case '\\': put(w, "\\\\", 2); break;
            case '\n': put(w, "\\n", 2); break;
            case '\r': put(w, "\\r", 2); break;
            case '\t': put(w, "\\t", 2); break;
            case '\b': put(w, "\\b", 2); break;
            case '\f': put(w, "\\f", 2); break;
            default:
                if (c < 0x20 || c == 0x7F) {
                    snprintf(tmp, sizeof(tmp), "\\u%04x", (unsigned)c);
                    puts_(w, tmp);
                } else {
                    put(w, (const char *)&p[i], 1);
                }
            }
            i++;
        } else {
            size_t n = utf8_seq_len(p + i, len - i);
            if (n == 0) {
                put(w, "\\ufffd", 6);
                i++;
            } else {
                put(w, (const char *)&p[i], n);
                i += n;
            }
        }
    }
    put(w, "\"", 1);
}

void jw_key(json_writer *w, const char *key)
{
    before_item(w);
    put_escaped(w, key, strlen(key));
    put(w, ": ", 2);
    w->after_key = 1;
}

void jw_string(json_writer *w, const char *s, size_t len)
{
    before_item(w);
    put_escaped(w, s, len);
}

void jw_cstring(json_writer *w, const char *s)
{
    if (s == NULL) jw_null(w);
    else jw_string(w, s, strlen(s));
}

void jw_uint(json_writer *w, uint64_t v)
{
    char tmp[32];
    before_item(w);
    snprintf(tmp, sizeof(tmp), "%" PRIu64, v);
    puts_(w, tmp);
}

void jw_int(json_writer *w, int64_t v)
{
    char tmp[32];
    before_item(w);
    snprintf(tmp, sizeof(tmp), "%" PRId64, v);
    puts_(w, tmp);
}

/*
 * decimals >= 0: fixed notation with that many decimals ("%.2f").
 * decimals <  0: "%.<-decimals>g", e.g. -9 round-trips a float32,
 *                -17 round-trips a float64.
 */
void jw_double(json_writer *w, double v, int decimals)
{
    char tmp[64];
    if (!isfinite(v)) { jw_null(w); return; }
    before_item(w);
    if (decimals >= 0) snprintf(tmp, sizeof(tmp), "%.*f", decimals, v);
    else snprintf(tmp, sizeof(tmp), "%.*g", -decimals, v);
    puts_(w, tmp);
}

void jw_bool(json_writer *w, int v)
{
    before_item(w);
    puts_(w, v ? "true" : "false");
}

void jw_null(json_writer *w)
{
    before_item(w);
    puts_(w, "null");
}

int jw_finish(json_writer *w)
{
    if (w->depth != 0) w->failed = 1;
    put(w, "\n", 1);
    return w->failed ? 1 : 0;
}
