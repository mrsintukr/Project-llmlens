import json
import sqlite3
import subprocess
from pathlib import Path

import pytest

from llmlens import gguf, storage
from llmlens.hardware import fingerprint, is_wsl, parse_cpuinfo
from llmlens.telemetry import Sample


# ---------------------------------------------------------------- storage

def new_run(conn, model="qwen2.5:3b"):
    return storage.create_run(conn, kind="profile", model=model, backend="ollama",
                              backend_url="http://h", backend_version="1", llmlens_version="0.1.0",
                              hardware={"gpu": None}, settings={"repeats": 2}, model_details=None,
                              gguf=None, baseline={"swap_used_mib": 0}, warnings=[])


def test_schema_created_and_roundtrip(tmp_path):
    db = tmp_path / "sub" / "r.db"
    conn = storage.open_db(db)
    assert conn.execute("PRAGMA user_version").fetchone()[0] == storage.SCHEMA_VERSION
    run = new_run(conn, model="it's \"quoted\"")
    storage.insert_step(conn, run, {"context_length": 512, "repeat": 1, "status": "ok",
                                    "decode_tps": 20.5, "warnings": ["w1"], "low_confidence": True})
    n = storage.insert_samples(conn, run, [Sample(0, 512, "prefill", 1, 2, 3, 4, 5, 6)] * 3)
    storage.finish_run(conn, run, status="completed", cliff={"cliff_context": None}, warnings=["x"])
    r = storage.get_run(conn, run)
    assert r["model"] == "it's \"quoted\"" and r["status"] == "completed"
    assert r["cliff"] == {"cliff_context": None} and r["warnings"] == ["x"] and r["finished_at"]
    steps = storage.get_steps(conn, run)
    assert steps[0]["decode_tps"] == 20.5 and steps[0]["warnings"] == ["w1"]
    assert steps[0]["low_confidence"] == 1 and n == 3
    conn.close()
    conn = storage.open_db(db)                 # reopening does not re-migrate
    assert storage.get_run(conn, run)["id"] == run


def test_duplicate_step_rejected_and_cascade_delete():
    conn = storage.open_db(":memory:")
    run = new_run(conn)
    row = {"context_length": 512, "repeat": 1, "status": "ok"}
    storage.insert_step(conn, run, row)
    with pytest.raises(sqlite3.IntegrityError):
        storage.insert_step(conn, run, row)
    storage.insert_samples(conn, run, [Sample(0, 512, "idle", None, None, None, None, 1, 1)])
    conn.execute("DELETE FROM runs WHERE id=?", (run,))
    assert conn.execute("SELECT COUNT(*) FROM profile_steps").fetchone()[0] == 0
    assert conn.execute("SELECT COUNT(*) FROM samples").fetchone()[0] == 0


def test_newer_schema_refused(tmp_path):
    db = tmp_path / "r.db"
    c = sqlite3.connect(db)
    c.execute("PRAGMA user_version = 99")
    c.close()
    with pytest.raises(storage.SchemaTooNew):
        storage.open_db(db)


def test_default_db_path(tmp_path):
    assert storage.default_db_path({"LLMLENS_DB": str(tmp_path / "x.db")}) == tmp_path / "x.db"
    assert storage.default_db_path({}).name == "results.db"


# ---------------------------------------------------------------- gguf

def test_path_from_modelfile():
    mf = "# comment\nFROM /root/.ollama/models/blobs/sha256-abc\nTEMPLATE x"
    assert gguf.path_from_modelfile(mf) == Path("/root/.ollama/models/blobs/sha256-abc")
    assert gguf.path_from_modelfile("FROM C:\\Users\\s\\blob") == Path("C:\\Users\\s\\blob")
    assert gguf.path_from_modelfile("FROM qwen2.5:3b") is None
    assert gguf.path_from_modelfile("") is None


def test_find_binary_order(tmp_path):
    exe = tmp_path / "gi"
    exe.write_text("")
    assert gguf.find_binary({"LLMLENS_GGUF_INSPECT": str(exe)}, tmp_path, lambda n: None) == exe
    assert gguf.find_binary({"LLMLENS_GGUF_INSPECT": str(tmp_path / "no")}, tmp_path,
                            lambda n: "/x") is None
    built = tmp_path / "c_core" / "build" / "gguf-inspect"
    built.parent.mkdir(parents=True)
    built.write_text("")
    assert gguf.find_binary({}, tmp_path, lambda n: "/usr/bin/gi") == built
    built.unlink()
    assert gguf.find_binary({}, tmp_path, lambda n: "/usr/bin/gi") == Path("/usr/bin/gi")
    assert gguf.find_binary({}, tmp_path, lambda n: None) is None


def fake_run(stdout="", stderr="", rc=0):
    def run(args, **kw):
        run.args = args
        return subprocess.CompletedProcess(args, rc, stdout, stderr)
    return run


REPORT = {"schema_version": 1, "model": {"max_ctx": 32768},
          "kv_cache": {"contexts": [{"context_length": 512, "weights_plus_kv_mib": 1852.8},
                                    {"context_length": 2048, "weights_plus_kv_mib": 1906.82}]}}


def test_inspect_success_and_predictions():
    run = fake_run(json.dumps(REPORT))
    r = gguf.inspect(Path("/b"), Path("/m"), [512, 2048], run_cmd=run)
    assert run.args == ["/b", "--ctx", "512,2048", "/m"]
    assert gguf.predicted_mib(r) == {512: 1852.8, 2048: 1906.82}
    assert gguf.predicted_mib({"kv_cache": None}) == {}


def test_inspect_errors():
    err = json.dumps({"error": {"code": "TRUNCATED", "message": "file ends"}})
    with pytest.raises(gguf.GgufInspectError) as e:
        gguf.inspect(Path("/b"), Path("/m"), [], run_cmd=fake_run(stderr=err, rc=3))
    assert e.value.code == "TRUNCATED" and "file ends" in str(e.value)
    with pytest.raises(gguf.GgufInspectError, match="schema_version 2"):
        gguf.inspect(Path("/b"), Path("/m"), [], run_cmd=fake_run(json.dumps({"schema_version": 2})))
    with pytest.raises(gguf.GgufInspectError, match="invalid JSON"):
        gguf.inspect(Path("/b"), Path("/m"), [], run_cmd=fake_run("nope"))


@pytest.mark.skipif(not (gguf.REPO_ROOT / "c_core" / "build" / "gguf-inspect").is_file(),
                    reason="c_core not built (run make in c_core/)")
def test_inspect_real_binary_on_fixture():
    fixture = gguf.REPO_ROOT / "c_core" / "build" / "fixtures" / "qwen2.gguf"
    if not fixture.is_file():
        pytest.skip("fixtures not written (run make test in c_core/)")
    r = gguf.inspect(gguf.find_binary({}), fixture, [512])
    assert r["kv_cache"]["bytes_per_token"] == 36864


# ---------------------------------------------------------------- hardware

CPUINFO = """processor\t: 0
model name\t: AMD Ryzen 5 4600H with Radeon Graphics
physical id\t: 0
core id\t: 0

processor\t: 1
model name\t: AMD Ryzen 5 4600H with Radeon Graphics
physical id\t: 0
core id\t: 0

processor\t: 2
model name\t: AMD Ryzen 5 4600H with Radeon Graphics
physical id\t: 0
core id\t: 1
"""


def test_cpuinfo_and_wsl():
    assert parse_cpuinfo(CPUINFO) == ("AMD Ryzen 5 4600H with Radeon Graphics", 2)
    assert parse_cpuinfo("") == (None, None)
    assert is_wsl("Linux version 5.15.167.4-microsoft-standard-WSL2")
    assert not is_wsl("Linux version 6.1.0")


def test_fingerprint_with_and_without_gpu():
    files = {"/proc/cpuinfo": CPUINFO, "/proc/version": "x microsoft x",
             "/proc/meminfo": "MemTotal: 16384000 kB\nSwapTotal: 4194304 kB\n"}

    def read(p):
        if p not in files:
            raise OSError(p)
        return files[p]

    hw = fingerprint(run_cmd=fake_run("NVIDIA GeForce GTX 1650, 4096, 620.70\n"), read_text=read)
    assert hw["gpu"] == {"name": "NVIDIA GeForce GTX 1650", "vram_total_mib": 4096,
                         "driver_version": "620.70"}
    assert hw["wsl"] and hw["ram_total_mib"] == 16000 and hw["swap_total_mib"] == 4096

    def missing(*a, **k):
        raise FileNotFoundError("nvidia-smi")
    assert fingerprint(run_cmd=missing, read_text=read)["gpu"] is None
    assert fingerprint(run_cmd=fake_run(rc=9), read_text=read)["gpu"] is None
