from llmlens.cliff_detector import StepSummary, detect, explain

GB = 1024 ** 3


def ok(ctx, decode=20.0, vram=2000, swap=100, size=2 * GB, size_vram=2 * GB, total=4096):
    return StepSummary(ctx, True, decode, vram, total, swap, size, size_vram)


def test_no_cliff():
    r = detect([ok(512), ok(2048, decode=19.0), ok(4096, decode=18.0)], baseline_swap_mib=100)
    assert r.cliff_context is None and r.safe_context == 4096 and r.baseline_context == 512
    assert r.flags == {}
    assert r.speed_ratio[4096] == 0.9
    assert "No hardware cliff" in explain(r)


def test_offload_rule():
    r = detect([ok(512), ok(4096, size_vram=GB)], 100)
    assert r.flags == {4096: ["offload"]} and r.cliff_context == 4096 and r.safe_context == 512


def test_vram_full_rule_boundary():
    limit = 0.92 * 4096                        # 3768.32
    r = detect([ok(512), ok(2048, vram=3768), ok(4096, vram=3769)], 100)
    assert 2048 not in r.flags and r.flags[4096] == ["vram_full"]
    assert limit < 3769


def test_speed_drop_rule_boundary():
    r = detect([ok(512, decode=20.0), ok(2048, decode=12.0), ok(4096, decode=11.9)], 100)
    assert 2048 not in r.flags                 # exactly 60% is not a drop
    assert r.flags[4096] == ["speed_drop"]


def test_swap_growth_rule():
    r = detect([ok(512), ok(2048, swap=356), ok(4096, swap=357)], baseline_swap_mib=100)
    assert 2048 not in r.flags and r.flags[4096] == ["swap_growth"]


def test_multiple_reasons_and_later_steps_still_flagged():
    r = detect([ok(512), ok(4096, decode=5.0, vram=4000, size_vram=GB), ok(8192, decode=3.0)], 100)
    assert r.flags[4096] == ["offload", "vram_full", "speed_drop"]
    assert r.flags[8192] == ["speed_drop"]
    assert r.cliff_context == 4096 and r.safe_context == 512
    text = explain(r)
    assert "4096" in text and "VRAM" in text and "25%" in text and "Safe context" in text


def test_failed_steps_ignored_and_baseline_is_smallest_ok():
    r = detect([StepSummary(512, False), ok(2048, decode=10.0), ok(4096, decode=5.0)], 100)
    assert r.baseline_context == 2048 and r.cliff_context == 4096 and r.safe_context == 2048
    assert 512 not in r.speed_ratio


def test_all_failed():
    r = detect([StepSummary(512, False)], 100)
    assert r.cliff_context is None and r.safe_context is None and r.baseline_context is None
    assert "No step finished" in explain(r)


def test_missing_data_skips_rules_with_notes():
    s = StepSummary(512, True, None, None, None, None, None, None)
    r = detect([s, StepSummary(2048, True, 1.0, None, None, None, None, None)], None)
    assert r.flags == {} and r.safe_context == 2048
    assert any("speed_drop" in n for n in r.notes)
    assert any("swap_growth" in n for n in r.notes)
    assert any("vram_full" in n for n in r.notes)


def test_cliff_at_first_step():
    r = detect([ok(512, size_vram=GB)], 100)
    assert r.cliff_context == 512 and r.safe_context is None
    assert "Even the smallest" in explain(r)


def test_to_json_uses_string_keys():
    r = detect([ok(512), ok(4096, size_vram=GB)], 100)
    j = r.to_json()
    assert j["flags"] == {"4096": ["offload"]} and "512" in j["speed_ratio"]
    assert j["thresholds"]["vram_full_fraction"] == 0.92
