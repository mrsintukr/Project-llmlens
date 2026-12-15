"""Find the context length where a model stops running well on this machine.

Pure functions only: summaries in, verdict out. No I/O, so every rule is easy
to test.

The four rules, from most to least direct:
  offload     Ollama itself says part of the model is not in VRAM
              (size_vram < size in /api/ps). Ollama decides this when it
              loads the model for a given num_ctx.
  vram_full   VRAM use above 92%. On Windows/WSL the NVIDIA driver can
              silently spill GPU memory into shared system RAM, which Ollama
              does not know about.
  speed_drop  Decode speed below 60% of the smallest context's speed. This is
              what the user feels, whatever the cause.
  swap_growth The whole machine is out of RAM and swapping to disk.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field

VRAM_FULL_FRACTION = 0.92
SWAP_GROWTH_MIB = 256
SPEED_DROP_FRACTION = 0.40      # flag when decode < (1 - 0.40) x baseline

THRESHOLDS = {
    "vram_full_fraction": VRAM_FULL_FRACTION,
    "swap_growth_mib": SWAP_GROWTH_MIB,
    "speed_drop_fraction": SPEED_DROP_FRACTION,
}


@dataclass(frozen=True)
class StepSummary:
    context: int
    ok: bool
    decode_tps: float | None = None
    peak_vram_mib: int | None = None
    vram_total_mib: int | None = None
    peak_swap_mib: int | None = None
    size: int | None = None          # /api/ps bytes
    size_vram: int | None = None


@dataclass
class CliffResult:
    cliff_context: int | None
    safe_context: int | None
    baseline_context: int | None
    flags: dict[int, list[str]] = field(default_factory=dict)
    speed_ratio: dict[int, float | None] = field(default_factory=dict)
    notes: list[str] = field(default_factory=list)
    thresholds: dict[str, float] = field(default_factory=lambda: dict(THRESHOLDS))

    def to_json(self) -> dict:
        d = asdict(self)
        # JSON object keys must be strings.
        d["flags"] = {str(k): v for k, v in self.flags.items()}
        d["speed_ratio"] = {str(k): v for k, v in self.speed_ratio.items()}
        return d


def step_flags(s: StepSummary, baseline_decode: float | None,
               baseline_swap_mib: int | None) -> list[str]:
    flags = []
    if s.size is not None and s.size_vram is not None and s.size_vram < s.size:
        flags.append("offload")
    if (s.peak_vram_mib is not None and s.vram_total_mib
            and s.peak_vram_mib > VRAM_FULL_FRACTION * s.vram_total_mib):
        flags.append("vram_full")
    if (baseline_decode and s.decode_tps is not None
            and s.decode_tps < (1 - SPEED_DROP_FRACTION) * baseline_decode):
        flags.append("speed_drop")
    if (baseline_swap_mib is not None and s.peak_swap_mib is not None
            and s.peak_swap_mib - baseline_swap_mib > SWAP_GROWTH_MIB):
        flags.append("swap_growth")
    return flags


def detect(steps: list[StepSummary], baseline_swap_mib: int | None) -> CliffResult:
    ok = sorted((s for s in steps if s.ok), key=lambda s: s.context)
    if not ok:
        return CliffResult(None, None, None, notes=["no successful steps"])

    base = ok[0]
    result = CliffResult(None, None, base.context)
    if base.decode_tps is None:
        result.notes.append("baseline step has no decode speed; speed_drop rule skipped")
    if baseline_swap_mib is None:
        result.notes.append("no swap baseline; swap_growth rule skipped")
    if all(s.peak_vram_mib is None for s in ok):
        result.notes.append("no GPU telemetry; vram_full rule skipped")

    for s in ok:
        result.speed_ratio[s.context] = (
            s.decode_tps / base.decode_tps
            if base.decode_tps and s.decode_tps is not None else None)
        f = step_flags(s, base.decode_tps, baseline_swap_mib)
        if f:
            result.flags[s.context] = f
            if result.cliff_context is None:
                result.cliff_context = s.context
        elif result.cliff_context is None:
            result.safe_context = s.context
    return result


REASON_TEXT = {
    "offload": "Ollama could not keep the whole model in VRAM",
    "vram_full": "VRAM was over {pct:.0f}% full",
    "speed_drop": "decode speed fell below {keep:.0f}% of the baseline",
    "swap_growth": "swap grew by more than {swap} MiB",
}


def explain(result: CliffResult) -> str:
    """One or two plain sentences for the end of a run."""
    if result.baseline_context is None:
        return "No step finished successfully, so no cliff could be measured."
    if result.cliff_context is None:
        return (f"No hardware cliff found up to {result.safe_context} tokens "
                f"(the largest context that was measured).")
    reasons = [REASON_TEXT[r].format(pct=VRAM_FULL_FRACTION * 100,
                                     keep=(1 - SPEED_DROP_FRACTION) * 100,
                                     swap=SWAP_GROWTH_MIB)
               for r in result.flags[result.cliff_context]]
    ratio = result.speed_ratio.get(result.cliff_context)
    speed = f" Decode speed there was {ratio:.0%} of the {result.baseline_context}-token speed." if ratio else ""
    safe = (f" Safe context on this machine: {result.safe_context} tokens."
            if result.safe_context else " Even the smallest context was flagged.")
    return (f"Hardware cliff at {result.cliff_context} tokens: " + "; ".join(reasons) + "."
            + speed + safe)
