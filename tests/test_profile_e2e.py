"""Full `llmlens profile` runs against a simulated Ollama + GPU.

The fake model behaves like a 2 GB model on a 4 GB GPU: up to 2048 tokens of
context everything fits in VRAM and decode runs at 25 tok/s; at 4096 Ollama
offloads 20% of the model and decode drops to 8 tok/s.
"""

import functools
import json

import pytest
from conftest import FakeClock, FakeGpu, FakeMem, FakeTransport, ScriptedGenerate

from llmlens import cli, storage
from llmlens.backend import OllamaClient
from llmlens.profiler import Profiler, ProfileSettings
from llmlens.telemetry import GpuReading

SIZE = 2_000_000_000
HW = {"os": "Linux", "wsl": False, "gpu": {"name": "NVIDIA GeForce GTX 1650",
                                           "vram_total_mib": 4096, "driver_version": "1"}}


class FakeOllama:
    def __init__(self, fail_at=None, chars_per_token=4.0, template_tokens=20):
        self.clock = FakeClock()
        self.t = FakeTransport(self.clock)
        self.gpu = FakeGpu()
        self.mem = FakeMem()
        self.fail_at = fail_at
        self.cpt = chars_per_token
        self.template = template_tokens
        self.num_ctx = None
        self.prompts = []
        self.t.json_routes.update({
            ("GET", "/api/version"): (200, {"version": "0.13.0"}),
            ("POST", "/api/show"): (200, self.show),
            ("GET", "/api/ps"): (200, self.ps),
        })
        self.t.generate_handler = self.generate
        self.t.json_routes[("POST", "/api/generate")] = (200, {"done": True})  # unload

    def show(self, body):
        return {"details": {"quantization_level": "Q8_0", "parameter_size": "3.1B"},
                "modelfile": "FROM /nonexistent/blob\n",
                "model_info": {"general.architecture": "qwen2", "qwen2.context_length": 4096}}

    def ps(self, body):
        if self.num_ctx is None:
            return {"models": []}
        vram = SIZE if self.num_ctx <= 2048 else int(SIZE * 0.8)
        return {"models": [{"name": "fake:latest", "size": SIZE, "size_vram": vram,
                            "context_length": self.num_ctx}]}

    def generate(self, body):
        ctx = body["options"]["num_ctx"]
        if ctx == self.fail_at and body["options"]["num_predict"] > 8:
            return ScriptedGenerate(error=__import__("llmlens.backend").backend.BackendError(
                "llama runner process has terminated: CUDA error: out of memory"))
        self.num_ctx = ctx
        self.prompts.append(body["prompt"])
        tps = 25.0 if ctx <= 2048 else 8.0
        self.gpu.reading = GpuReading(2500 if ctx <= 2048 else 4000, 4096, 95, 60)
        prompt_tokens = self.template + int(len(body["prompt"]) / self.cpt)
        n = body["options"]["num_predict"]
        return ScriptedGenerate(
            chunks=["w"] * min(n, 20), ttft_s=prompt_tokens / 2000, per_token_s=1 / tps,
            final={"prompt_eval_count": prompt_tokens,
                   "prompt_eval_duration": int(prompt_tokens / 2000 * 1e9),
                   "eval_count": n, "eval_duration": int(n / tps * 1e9)})


def make_profiler(fake: FakeOllama, conn, **kw):
    client = OllamaClient("http://fake:1", transport=fake.t, clock=fake.clock)
    return Profiler(client, conn, db_path=":memory:", hardware_fn=lambda: dict(HW),
                    gpu_factory=lambda ms: fake.gpu, mem=fake.mem, clock=fake.clock,
                    start_sampler_thread=False, sleep=lambda s: None, which=lambda n: "/x",
                    log=lambda m: None, **kw)


def test_ramp_finds_offload_cliff_and_stores_everything():
    fake = FakeOllama()
    conn = storage.open_db(":memory:")
    s = ProfileSettings(contexts=[512, 2048, 4096, 8192], repeats=2, num_predict=64)
    summary = make_profiler(fake, conn).run("fake", s)

    assert summary.status == "completed"
    assert [st.status for st in summary.steps] == ["ok", "ok", "ok", "skipped"]  # 8192 > max 4096
    by_ctx = {st.context: st for st in summary.steps}
    assert by_ctx[512].to_json()["decode_tps"] == pytest.approx(25.0)
    assert by_ctx[4096].flags == ["offload", "vram_full", "speed_drop"]
    assert summary.cliff.cliff_context == 4096 and summary.cliff.safe_context == 2048
    assert by_ctx[4096].speed_ratio == pytest.approx(8 / 25)
    assert "Hardware cliff at 4096" in summary.explanation

    # Calibration found 4 chars/token, so prompts land within 10% of target.
    for st in summary.steps[:3]:
        target = st.context - 64 - 64
        assert abs(st.to_json()["prompt_tokens"] - target) <= 0.1 * target
    assert len(set(fake.prompts)) == len(fake.prompts)          # every prompt unique (nonce)
    assert by_ctx[2048].to_json()["peak_vram_mib"] == 2500
    assert by_ctx[4096].to_json()["peak_vram_mib"] == 4000

    run = storage.get_run(conn, summary.run_id)
    assert run["status"] == "completed" and run["cliff"]["cliff_context"] == 4096
    assert run["baseline"]["swap_used_mib"] == 100
    assert any("not visible" in w for w in run["warnings"])     # FROM path doesn't exist
    rows = storage.get_steps(conn, summary.run_id)
    assert [(r["context_length"], r["repeat"], r["status"]) for r in rows] == [
        (512, 1, "ok"), (512, 2, "ok"), (2048, 1, "ok"), (2048, 2, "ok"),
        (4096, 1, "ok"), (4096, 2, "ok"), (8192, 0, "skipped")]
    phases = {r[0] for r in conn.execute("SELECT phase FROM samples")}
    assert {"prefill", "decode"} <= phases
    assert fake.gpu.started and fake.gpu.stopped

    j = summary.to_json()
    json.dumps(j)                                                # serialisable
    assert j["cliff"]["flags"] == {"4096": ["offload", "vram_full", "speed_drop"]}


def test_failed_step_gives_partial_run():
    fake = FakeOllama(fail_at=2048)
    conn = storage.open_db(":memory:")
    summary = make_profiler(fake, conn).run("fake", ProfileSettings(contexts=[512, 2048],
                                                                     repeats=1, num_predict=32))
    assert summary.status == "partial"
    assert summary.steps[1].status == "error" and "out of memory" in summary.steps[1].error
    assert storage.get_run(conn, summary.run_id)["status"] == "partial"


def test_resize_when_tokenizer_differs_from_calibration():
    # Calibration measures 4 chars/token, but long prompts tokenize at 3 chars/token.
    fake = FakeOllama()
    orig = fake.generate

    def generate(body):
        if body["options"]["num_ctx"] == 2048 and body["options"]["num_predict"] > 8:
            fake.cpt = 3.0
        return orig(body)

    fake.t.generate_handler = generate
    conn = storage.open_db(":memory:")
    summary = make_profiler(fake, conn).run("fake", ProfileSettings(contexts=[2048], repeats=1,
                                                                     num_predict=64))
    st = summary.steps[0]
    target = 2048 - 64 - 64
    assert abs(st.to_json()["prompt_tokens"] - target) <= 0.1 * target
    assert not st.warnings


# ---------------------------------------------------------------- CLI level

@pytest.fixture
def patched_cli(monkeypatch):
    fake = FakeOllama()
    monkeypatch.setattr(cli, "OllamaClient", lambda host, timeout_s: OllamaClient(
        host, timeout_s, transport=fake.t, clock=fake.clock))
    monkeypatch.setattr(cli, "Profiler", functools.partial(
        Profiler, hardware_fn=lambda: dict(HW), gpu_factory=lambda ms: fake.gpu, mem=fake.mem,
        clock=fake.clock, start_sampler_thread=False, sleep=lambda s: None,
        which=lambda n: "/x", log=lambda m: None))
    return fake


def test_cli_table_and_json(patched_cli, tmp_path, capsys):
    db = tmp_path / "r.db"
    assert cli.main(["profile", "fake", "--contexts", "2048,512,512", "--repeats", "1",
                     "--db", str(db), "--no-gguf"]) == 0
    out = capsys.readouterr().out
    assert "GTX 1650" in out and "No hardware cliff found up to 2048" in out
    assert cli.main(["profile", "fake", "--contexts", "512,4096", "--repeats", "1",
                     "--db", str(db), "--no-gguf", "--json"]) == 0
    j = json.loads(capsys.readouterr().out)
    assert j["schema_version"] == 1 and j["cliff"]["cliff_context"] == 4096 and j["run_id"] == 2


def test_cli_error_exit_codes(patched_cli, tmp_path, capsys):
    db = str(tmp_path / "r.db")
    patched_cli.t.json_routes[("POST", "/api/show")] = (404, {"error": "model not found"})
    assert cli.main(["profile", "nope", "--db", db]) == 3
    assert "ollama pull nope" in capsys.readouterr().err
    patched_cli.t.unreachable = True
    assert cli.main(["profile", "x", "--db", db]) == 2


@pytest.mark.parametrize("args", [
    ["profile", "m", "--contexts", "100"],
    ["profile", "m", "--contexts", "abc"],
    ["profile", "m", "--repeats", "0"],
    ["profile", "m", "--gguf", "a", "--no-gguf"],
    ["bogus"],
])
def test_cli_usage_errors_exit_1(args, tmp_path, capsys):
    with pytest.raises(SystemExit) as e:
        rc = cli.main(args + ["--db", str(tmp_path / "r.db")] if args[0] == "profile" else args)
        raise SystemExit(rc)
    assert e.value.code == 1


# ---------------------------------------------------------------- real-run fixes

def _with_cache(fake, cached):
    orig = fake.generate

    def generate(body):
        g = orig(body)
        g.final["prompt_eval_cached_count"] = cached
        return g
    fake.t.generate_handler = generate


def test_template_sized_cache_hit_is_not_a_warning_and_prefill_uses_uncached():
    fake = FakeOllama(template_tokens=20)
    _with_cache(fake, 20)                       # just the chat template, like Qwen's system prompt
    conn = storage.open_db(":memory:")
    summary = make_profiler(fake, conn).run("fake", ProfileSettings(contexts=[2048], repeats=1,
                                                                     num_predict=32))
    st = summary.steps[0]
    assert not any("cache" in w for w in st.warnings)
    row = st.repeats[0]
    # fake prefill time = prompt_tokens / 2000 s, so uncached speed is below 2000 tok/s
    assert row["prompt_tps"] == pytest.approx((row["prompt_tokens"] - 20) / (row["prompt_tokens"] / 2000))


def test_large_cache_hit_warns():
    fake = FakeOllama()
    _with_cache(fake, 500)
    conn = storage.open_db(":memory:")
    summary = make_profiler(fake, conn).run("fake", ProfileSettings(contexts=[2048], repeats=1,
                                                                     num_predict=32))
    assert any("500 prompt tokens came from" in w for w in summary.steps[0].warnings)


def test_unreadable_gguf_gives_permission_hint():
    fake = FakeOllama()
    conn = storage.open_db(":memory:")
    p = make_profiler(fake, conn, check_file=lambda path: "permission")
    summary = p.run("fake", ProfileSettings(contexts=[512], repeats=1, num_predict=32))
    assert any("no permission" in w and "chmod" in w for w in summary.warnings)


def test_check_file(tmp_path):
    from llmlens.profiler import check_file
    f = tmp_path / "blob"
    f.write_bytes(b"GGUF")
    assert check_file(f) == "ok"
    assert check_file(tmp_path / "nope") == "missing"
    assert check_file(tmp_path) == "missing"     # a directory is not a GGUF file
