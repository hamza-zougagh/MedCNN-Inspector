"""Fast, clean-CI-safe offline smoke test for `examples/benchmarks/run_benchmarks.py`."""

import importlib.util
import json
from pathlib import Path
import time

import pandas as pd


def _load_benchmark_module():
    script_path = Path(__file__).resolve().parents[2] / "examples" / "benchmarks" / "run_benchmarks.py"
    spec = importlib.util.spec_from_file_location("medcnn_run_benchmarks", script_path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_benchmarks_smoke_mode_runs_offline_and_produces_complete_bundles(tmp_path, capsys):
    bench = _load_benchmark_module()
    out_dir = tmp_path / "smoke_out"
    t0 = time.perf_counter()
    rc = bench.main(["--smoke-test", "--out-dir", str(out_dir)])
    elapsed = time.perf_counter() - t0
    assert rc == 0
    assert elapsed < 30.0, f"Smoke test took too long on CPU: {elapsed:.2f}s"

    payload = json.loads(capsys.readouterr().out)
    assert set(payload.keys()) == {"pneumonia", "multiclass"}

    for suite in ("pneumonia", "multiclass"):
        info = payload[suite]
        report_md = Path(info["report_md"])
        report_html = Path(info["report_html"])
        comp_csv = Path(info["comparison_csv"])
        assert report_md.is_file()
        assert report_html.is_file()
        assert comp_csv.is_file()
        df = pd.read_csv(comp_csv)
        assert len(df) == info["n_runs"]
        assert info["n_runs"] >= 5
        assert "<svg" in report_html.read_text(encoding="utf-8")
        assert "not clinically validated" in report_md.read_text(encoding="utf-8")

        # Verify every archived run inside this suite has provenance.json
        for archive_path in df["archive_path"]:
            prov = Path(archive_path) / "provenance.json"
            assert prov.is_file()
            prov_data = json.loads(prov.read_text(encoding="utf-8"))
            assert prov_data["schema_version"] == "2.0"
