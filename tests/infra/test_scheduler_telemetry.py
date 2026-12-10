from __future__ import annotations

from src.common.scheduler.telemetry import GpuSample, parse_dcgm, parse_nvidia_smi, summarize


def test_parse_nvidia_smi() -> None:
    text = "0, 1024, 55, 20\n1, 2048, 0, 13\n"
    parsed = parse_nvidia_smi(text)

    assert parsed["0"]["memory_used_mb"] == 1024
    assert parsed["0"]["gpu_util_pct"] == 55
    assert parsed["1"]["memory_util_pct"] == 13


def test_parse_dcgm() -> None:
    text = "# Entity GRACT DRAMA\nGPU 0 0.552 0.123\n1 0.900 0.850\n"
    parsed = parse_dcgm(text)

    assert parsed["0"]["sm_active_ratio"] == 0.552
    assert parsed["0"]["memory_bw_ratio"] == 0.123
    assert parsed["1"]["sm_active_ratio"] == 0.9


def test_summarize_skips_missing_fields() -> None:
    samples = [
        GpuSample(at=1.0, gpu_id="0", memory_used_mb=100, sm_active_ratio=0.5),
        GpuSample(at=2.0, gpu_id="0", memory_used_mb=300, sm_active_ratio=0.7),
    ]
    summary = summarize(samples)

    assert summary["samples"] == 2
    assert summary["peak_memory_mb"] == 300
    assert summary["avg_sm_active_ratio"] == 0.6
    assert summary["avg_gpu_util_pct"] is None
