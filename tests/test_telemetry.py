import io
import subprocess

from conftest import FakeClock, FakeGpu, FakeMem

from llmlens.telemetry import (GpuReading, NvidiaSmiStream, Sampler, parse_gpu_line,
                               parse_meminfo)


def test_parse_gpu_line():
    assert parse_gpu_line("3512, 4096, 87, 61\n") == GpuReading(3512, 4096, 87, 61)
    assert parse_gpu_line("3512, 4096, [N/A], [N/A]") == GpuReading(3512, 4096, None, None)
    assert parse_gpu_line("1.5, 4096, 0, 40").vram_used_mib == 1
    assert parse_gpu_line("[N/A], [N/A], [N/A], [N/A]") is None
    assert parse_gpu_line("NVIDIA-SMI has failed") is None
    assert parse_gpu_line("1, 2, 3") is None
    assert parse_gpu_line("") is None


def test_parse_meminfo():
    text = ("MemTotal:       16000000 kB\nMemFree:  100 kB\nMemAvailable:   10000000 kB\n"
            "SwapTotal:       4194304 kB\nSwapFree:        3145728 kB\n")
    m = parse_meminfo(text)
    assert m.ram_used_mib == (16000000 - 10000000) // 1024
    assert m.swap_used_mib == 1024
    assert parse_meminfo("garbage").ram_used_mib is None


def test_sampler_labels_and_windows():
    clock = FakeClock(0.0)
    gpu, mem = FakeGpu(), FakeMem()
    s = Sampler(250, gpu, mem, clock)
    s.set_context(2048)
    s.set_phase("prefill")
    start = s.mark()
    gpu.reading = GpuReading(3000, 4096, 90, 60)
    clock.advance(0.25)
    s.tick()
    s.set_phase("decode")
    gpu.reading = GpuReading(3900, 4096, 95, 70)
    mem.reading = mem.reading.__class__(7000, 300)
    clock.advance(0.25)
    s.tick()
    end = s.mark()
    w = s.window(start, end)
    assert [x.phase for x in w] == ["prefill", "decode"]
    assert [x.t_ms for x in w] == [250, 500]
    assert max(x.vram_used_mib for x in w) == 3900 and w[1].swap_used_mib == 300
    assert all(x.context == 2048 for x in w)
    assert len(s.drain()) == 2 and s.drain() == []


def test_sampler_without_gpu_keeps_memory():
    class NoReading:
        def latest(self):
            return None
    s = Sampler(250, NoReading(), FakeMem(5000, 0), FakeClock())
    x = s.tick()
    assert x.vram_used_mib is None and x.ram_used_mib == 5000


def test_sampler_thread_starts_and_stops_quickly():
    s = Sampler(50, FakeGpu(), FakeMem())
    s.start()
    s.stop()
    s.stop()  # idempotent


class FakeProc:
    def __init__(self, lines):
        self.stdout = io.StringIO("".join(lines))
        self.terminated = False

    def poll(self):
        return None if not self.terminated else 0

    def terminate(self):
        self.terminated = True

    def wait(self, timeout=None):
        return 0

    def kill(self):
        self.terminated = True


def test_nvidia_smi_stream_reads_lines_and_stops():
    proc = FakeProc(["100, 4096, 1, 40\n", "200, 4096, 2, 41\n"])
    captured = {}

    def popen(cmd, **kw):
        captured["cmd"] = cmd
        return proc

    smi = NvidiaSmiStream(250, popen=popen)
    assert smi.start()
    smi._reader.join(timeout=2)
    assert "--loop-ms=250" in captured["cmd"]
    # The fake stream ended, so the reader clears the value (no stale data).
    assert smi.latest() is None
    smi.stop()
    assert proc.terminated


def test_nvidia_smi_missing():
    def popen(cmd, **kw):
        raise FileNotFoundError("nvidia-smi")
    smi = NvidiaSmiStream(250, popen=popen)
    assert smi.start() is False and smi.available is False
    smi.stop()


def test_real_command_is_well_formed():
    smi = NvidiaSmiStream(500, gpu_index=1)
    assert smi.cmd[:2] == ["nvidia-smi", "--id=1"]
    assert "--format=csv,noheader,nounits" in smi.cmd
    assert subprocess  # module used by default popen
