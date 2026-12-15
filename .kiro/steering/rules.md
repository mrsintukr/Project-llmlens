# llmlens Engineering & Learning Rules
1. Environment: Lenovo IdeaPad Gaming 3 (NVIDIA GPU, Windows / WSL2 Ubuntu). Ensure C code compiles cleanly with `gcc -std=c99 -Wall -Wextra -Werror` and Python targets 3.11+.
2. Zero Bloat: Do NOT add LangChain, LlamaIndex, Docker, React, Next.js, or heavy plotting libraries. Use Python standard library, `httpx`, `psutil`, `typer` (or `argparse`), and `pytest`.
3. Strict C Safety: All binary parsing in C must perform explicit bounds checks, handle EOF/truncated files safely without segfaults, and free all heap allocations cleanly (valgrind/ASan clean).
4. Spec Before Code: For every milestone, produce clear `requirements.md`, `design.md`, and `tasks.md` with explicit data contracts before generating source files.
5. Explain Tradeoffs: Include brief comments explaining non-obvious systems concepts (endianness, KV-cache math, TTFT vs decode throughput) so the author understands every file.
6. Offline Tests Mandatory: Every Python module and C component must have automated tests using mocked HTTP streams or synthetic GGUF byte buffers so tests run in <3 seconds without a live model.
7. Teaching Mode: The author wants to learn while Kiro writes all the code. For every milestone, explain the important concepts in plain, simple language (what it is, why it matters, where it appears in the code), both in chat and in `docs/learn/`. Do not leave coding exercises and do not quiz the author.
