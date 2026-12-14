# gguf-inspect build. Run from c_core/:
#   make            build build/gguf-inspect
#   make test       unit tests + CLI smoke test
#   make asan       same tests under AddressSanitizer + UBSan
#   make valgrind   unit tests under valgrind (if installed)
#   make clean

CC      = gcc
CFLAGS  = -std=c99 -Wall -Wextra -Werror -pedantic -O2
SAN     = -fsanitize=address,undefined -fno-sanitize-recover=all -fno-omit-frame-pointer -g -O1
LDLIBS  =

BUILD   = build
LIB_SRC = src/gguf_parser.c src/kv_math.c src/model_info.c src/json_writer.c
HDRS    = $(wildcard src/*.h) $(wildcard tests/*.h)
TEST_SRC = tests/harness.c tests/test_gguf_parser.c tests/test_kv_math.c \
           tests/test_json_writer.c tests/run_tests.c

.PHONY: all test asan valgrind clean

all: $(BUILD)/gguf-inspect

$(BUILD)/gguf-inspect: $(LIB_SRC) src/main.c $(HDRS)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -o $@ $(LIB_SRC) src/main.c $(LDLIBS)

$(BUILD)/run_tests: $(LIB_SRC) $(TEST_SRC) $(HDRS)
	@mkdir -p $(BUILD)
	$(CC) $(CFLAGS) -Isrc -o $@ $(LIB_SRC) $(TEST_SRC) $(LDLIBS)

test: $(BUILD)/gguf-inspect $(BUILD)/run_tests
	./$(BUILD)/run_tests $(BUILD)
	sh tests/cli_smoke.sh $(BUILD)

# Separate output dir so sanitizer and normal builds never mix.
asan:
	@mkdir -p $(BUILD)/asan
	$(CC) $(CFLAGS) $(SAN) -o $(BUILD)/asan/gguf-inspect $(LIB_SRC) src/main.c $(LDLIBS)
	$(CC) $(CFLAGS) $(SAN) -Isrc -o $(BUILD)/asan/run_tests $(LIB_SRC) $(TEST_SRC) $(LDLIBS)
	./$(BUILD)/asan/run_tests $(BUILD)/asan
	sh tests/cli_smoke.sh $(BUILD)/asan

valgrind: $(BUILD)/run_tests
	@if command -v valgrind >/dev/null 2>&1; then \
		valgrind --leak-check=full --error-exitcode=1 ./$(BUILD)/run_tests $(BUILD); \
	else \
		echo "valgrind not installed (sudo apt install valgrind); skipping"; \
	fi

clean:
	rm -rf $(BUILD)
