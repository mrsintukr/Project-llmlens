"""Deterministic filler prompts sized to a target number of tokens.

Ollama has no "count tokens" endpoint, so we measure the ratio once:
send a known number of characters, read back `prompt_eval_count`, and use
characters-per-token to size every later prompt. Plain English filler is
roughly 4-5 characters per token for Qwen/Llama tokenizers.
"""

from __future__ import annotations

import random

# Plain, common words: they tokenize predictably (mostly one token each).
WORDS: tuple[str, ...] = tuple("""
the of and to in is that for it as was with be by on not he this are or his
from at which but have an they you were her she there been one all we their
has would when if so no what up out can more about into than them only other
time new some could these two may first then do any like my now over such our
man me even most made after also did many before must through back years where
much your way well down should because each just those people how too little
state good very make world still own see men work long here get both between
life being under never day same another know while last might great old year
off come since against go came right used take three states himself few house
use during without again place around however home small found thought went
say part once general high upon school every best water city river garden road
market window letter morning evening table paper light music field village
station bridge train winter summer autumn spring forest hill valley harbour
lamp clock kitchen engine library teacher student doctor farmer painter writer
simple careful quiet bright early late warm cold green blue yellow heavy gentle
open close carry follow build learn remember notice explain describe arrive
""".split())

NONCE_FMT = "[run {run} step {step} rep {rep} id {tag}]"


def filler(n_chars: int, seed: int) -> str:
    """About `n_chars` characters of sentence-shaped filler, same for same seed."""
    rng = random.Random(seed)
    out: list[str] = []
    length = 0
    while length < n_chars:
        n = rng.randint(8, 16)
        words = [rng.choice(WORDS) for _ in range(n)]
        sentence = " ".join(words).capitalize() + "."
        out.append(sentence)
        length += len(sentence) + 1
    return " ".join(out)


def nonce(run_id: int, step: int, repeat: int, seed: int) -> str:
    """Unique first line per request.

    Ollama reuses the KV cache for a prompt prefix it has already processed.
    A different first line makes the whole prompt new, so every measured
    request really pays for full prefill.
    """
    tag = f"{random.Random(f'{seed}-{run_id}-{step}-{repeat}').getrandbits(32):08x}"
    return NONCE_FMT.format(run=run_id, step=step, rep=repeat, tag=tag)


def build_prompt(nonce_line: str, body: str) -> str:
    return (f"{nonce_line}\nRead the following notes.\n\n{body}\n\n"
            "Now continue writing these notes in the same style for as long as you can.")


PROMPT_OVERHEAD_CHARS = len(build_prompt(NONCE_FMT.format(run=0, step=0, rep=0, tag="00000000"), ""))


def target_tokens(context: int, num_predict: int, margin: int = 64) -> int:
    """Prompt size that leaves room for the answer and the chat template."""
    return max(16, context - num_predict - margin)


def chars_for_tokens(tokens: int, chars_per_token: float) -> int:
    return max(1, int(tokens * chars_per_token))


def within(measured: int | None, target: int, tol: float = 0.10) -> bool:
    if measured is None or target <= 0:
        return False
    return abs(measured - target) <= tol * target
