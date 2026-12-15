import pytest

from llmlens import prompts
from llmlens.stats import max_or_none, mean_or_none, median, ns_to_ms, rate


def test_filler_is_deterministic_and_sized():
    a, b = prompts.filler(5000, seed=1), prompts.filler(5000, seed=1)
    assert a == b
    assert prompts.filler(5000, seed=2) != a
    assert 5000 <= len(a) <= 5000 + 200          # overshoots by at most one sentence
    assert a[0].isupper() and a.endswith(".")


def test_nonce_unique_per_request():
    n = {prompts.nonce(1, step, rep, 42) for step in (512, 2048) for rep in (1, 2)}
    assert len(n) == 4
    assert prompts.nonce(1, 512, 1, 42) == prompts.nonce(1, 512, 1, 42)


def test_prompt_shape_and_overhead_constant():
    p = prompts.build_prompt("[run 1 step 2 rep 3 id abcdef01]", "BODY")
    assert p.startswith("[run 1") and "BODY" in p and p.endswith("as you can.")
    assert len(p) - len("BODY") == pytest.approx(prompts.PROMPT_OVERHEAD_CHARS, abs=3)


def test_target_and_within():
    assert prompts.target_tokens(4096, 128) == 4096 - 128 - 64
    assert prompts.target_tokens(100, 128) == 16
    assert prompts.within(110, 100) and prompts.within(90, 100)
    assert not prompts.within(111, 100) and not prompts.within(None, 100)
    assert prompts.chars_for_tokens(100, 4.2) == 420


def test_rate_and_helpers():
    assert rate(100, 2_000_000_000) == 50.0
    assert rate(0, 1) is None and rate(10, 0) is None and rate(None, 5) is None
    assert ns_to_ms(1_500_000) == 1.5 and ns_to_ms(None) is None
    assert median([3, None, 1, 2]) == 2 and median([None]) is None
    assert max_or_none([None, 4, 2]) == 4 and max_or_none([]) is None
    assert mean_or_none([2, None, 4]) == 3
