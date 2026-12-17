"""Checks for the evaluation and benchmark scripts that need no data or weights."""

import subprocess
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "scripts"))

import benchmark  # noqa: E402


def run(*args):
    return subprocess.run([sys.executable, *args], cwd=ROOT, capture_output=True, text=True)


def test_evaluate_rejects_missing_data_yaml(tmp_path):
    r = run("scripts/evaluate.py", "--weights", "x.pt", "--data", str(tmp_path / "none.yaml"))
    assert r.returncode != 0
    assert "data.yaml not found" in r.stderr


def test_evaluate_rejects_missing_split(tmp_path):
    y = tmp_path / "data.yaml"
    y.write_text("train: a\nval: b\nnames: [fish]\n", encoding="utf-8")
    r = run("scripts/evaluate.py", "--weights", "x.pt", "--data", str(y), "--split", "test")
    assert r.returncode != 0
    assert "no 'test' key" in r.stderr


def test_evaluate_refuses_train_split(tmp_path):
    r = run("scripts/evaluate.py", "--weights", "x.pt", "--data", "d.yaml", "--split", "train")
    assert r.returncode != 0


def test_ram_is_read_or_none():
    total, free = benchmark.ram_gb()
    if total is not None:
        assert total > 0 and 0 <= free <= total


def test_latency_stats_percentiles():
    s = benchmark.stats([i / 1000 for i in range(1, 101)])  # 1..100 ms
    assert s["runs"] == 100
    assert s["p50_ms"] == round(float(np.percentile(np.arange(1, 101), 50)), 2)
    assert s["p95_ms"] == round(float(np.percentile(np.arange(1, 101), 95)), 2)
