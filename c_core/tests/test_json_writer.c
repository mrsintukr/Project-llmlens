/* test_json_writer.c - exact output, escaping, and UTF-8 sanitising. */
#include "harness.h"
#include "json_writer.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

/* Write one string value and compare the exact output. */
static void check_escape(const char *in, size_t len, const char *want, int line)
{
    json_writer w;
    jw_init(&w);
    jw_string(&w, in, len);
    h_check_str(w.buf, want, "escaped string", __FILE__, line);
    jw_free(&w);
}

#define ESC(in, want) check_escape((in), sizeof(in) - 1, (want), __LINE__)

static void t_layout(void)
{
    json_writer w;
    h_section("pretty-print layout");
    jw_init(&w);
    jw_begin_object(&w);
    jw_key(&w, "a");
    jw_uint(&w, 1);
    jw_key(&w, "b");
    jw_begin_array(&w);
    jw_int(&w, -2);
    jw_bool(&w, 1);
    jw_null(&w);
    jw_end_array(&w);
    jw_key(&w, "empty_o");
    jw_begin_object(&w);
    jw_end_object(&w);
    jw_key(&w, "empty_a");
    jw_begin_array(&w);
    jw_end_array(&w);
    jw_key(&w, "d");
    jw_double(&w, 72.0, 2);
    jw_key(&w, "s");
    jw_cstring(&w, NULL);
    jw_end_object(&w);
    CHECK(jw_finish(&w) == 0);
    CHECK_STR(w.buf,
              "{\n"
              "  \"a\": 1,\n"
              "  \"b\": [\n"
              "    -2,\n"
              "    true,\n"
              "    null\n"
              "  ],\n"
              "  \"empty_o\": {},\n"
              "  \"empty_a\": [],\n"
              "  \"d\": 72.00,\n"
              "  \"s\": null\n"
              "}\n");
    jw_free(&w);

    jw_init(&w);
    jw_end_object(&w); /* unbalanced close */
    CHECK(jw_finish(&w) != 0);
    jw_free(&w);

    jw_init(&w);
    jw_begin_object(&w); /* never closed */
    CHECK(jw_finish(&w) != 0);
    jw_free(&w);
}

static void t_numbers(void)
{
    json_writer w;
    h_section("numbers");
    jw_init(&w);
    jw_begin_array(&w);
    jw_uint(&w, UINT64_MAX);
    jw_int(&w, INT64_MIN);
    jw_double(&w, NAN, 2);
    jw_double(&w, HUGE_VAL, 2);
    jw_double(&w, -HUGE_VAL, -9);
    jw_double(&w, 1000000.0, -9);
    jw_double(&w, 4.98765, 3);
    jw_end_array(&w);
    CHECK(jw_finish(&w) == 0);
    CHECK_STR(w.buf, "[\n  18446744073709551615,\n  -9223372036854775808,\n  null,\n"
                     "  null,\n  null,\n  1000000,\n  4.988\n]\n");
    jw_free(&w);
}

static void t_escaping(void)
{
    h_section("escaping and UTF-8");
    ESC("plain", "\"plain\"");
    ESC("q\"b\\s/", "\"q\\\"b\\\\s/\"");
    ESC("\n\r\t\b\f", "\"\\n\\r\\t\\b\\f\"");
    ESC("\x01\x1f\x7f", "\"\\u0001\\u001f\\u007f\"");
    ESC("a\0b", "\"a\\u0000b\"");
    ESC("\xc3\xa9", "\"\xc3\xa9\"");                   /* 2-byte: e-acute */
    ESC("\xe2\x82\xac", "\"\xe2\x82\xac\"");           /* 3-byte: euro */
    ESC("\xf0\x9f\x98\x80", "\"\xf0\x9f\x98\x80\"");   /* 4-byte: emoji */
    ESC("\x80", "\"\\ufffd\"");                        /* lone continuation */
    ESC("\xc0\xaf", "\"\\ufffd\\ufffd\"");             /* overlong '/' */
    ESC("\xe0\x80\xaf", "\"\\ufffd\\ufffd\\ufffd\"");  /* overlong 3-byte */
    ESC("\xed\xa0\x80", "\"\\ufffd\\ufffd\\ufffd\"");  /* UTF-16 surrogate */
    ESC("\xf4\x90\x80\x80", "\"\\ufffd\\ufffd\\ufffd\\ufffd\""); /* > U+10FFFF */
    ESC("\xf5", "\"\\ufffd\"");
    ESC("ok\xe2\x82", "\"ok\\ufffd\\ufffd\"");         /* cut-off sequence at end */
    ESC("\xc3(", "\"\\ufffd(\"");                      /* bad continuation */
}

void test_json_writer(void)
{
    printf("json_writer\n");
    t_layout();
    t_numbers();
    t_escaping();
}
