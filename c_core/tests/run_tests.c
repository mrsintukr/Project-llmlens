/*
 * run_tests.c - test entry point.
 *
 *   run_tests [TMP_DIR]                 run all unit tests (TMP_DIR for file tests)
 *   run_tests --write-fixtures DIR      write GGUF fixtures for cli_smoke.sh
 */
#include "harness.h"

#include <stdio.h>
#include <string.h>
#include <time.h>

static int write_bytes(const char *dir, const char *name, const void *p, size_t n)
{
    char path[1024];
    FILE *f;
    size_t w;
    snprintf(path, sizeof(path), "%s/%s", dir, name);
    f = fopen(path, "wb");
    if (f == NULL) {
        fprintf(stderr, "cannot write %s\n", path);
        return 1;
    }
    w = fwrite(p, 1, n, f);
    if (fclose(f) != 0 || w != n) {
        fprintf(stderr, "short write to %s\n", path);
        return 1;
    }
    return 0;
}

static int write_fixtures(const char *dir)
{
    gbuf g, v1;
    fixture_layout lay;
    int rc = 0;

    build_qwen2_fixture(&g, &lay);
    rc |= write_bytes(dir, "qwen2.gguf", g.data, g.len);
    rc |= write_bytes(dir, "truncated_header.gguf", g.data, lay.infos_end - 10);
    rc |= write_bytes(dir, "truncated_data.gguf", g.data, lay.data_offset + 100);
    rc |= write_bytes(dir, "not_gguf.bin", "hello world\n", 12);
    gb_init(&v1);
    gb_header(&v1, 1, 0, 0);
    rc |= write_bytes(dir, "v1.gguf", v1.data, v1.len);
    gb_free(&v1);
    gb_free(&g);
    return rc;
}

int main(int argc, char **argv)
{
    const char *tmp_dir = ".";
    clock_t t0;
    double secs;

    if (argc == 3 && strcmp(argv[1], "--write-fixtures") == 0) {
        return write_fixtures(argv[2]);
    }
    if (argc >= 2) tmp_dir = argv[1];

    t0 = clock();
    test_gguf_parser(tmp_dir);
    test_kv_math();
    test_json_writer();
    secs = (double)(clock() - t0) / CLOCKS_PER_SEC;

    printf("\n%d checks, %d failures (%.2f s CPU)\n", h_checks, h_failures, secs);
    if (h_failures == 0) printf("ALL TESTS PASSED\n");
    return h_failures == 0 ? 0 : 1;
}
