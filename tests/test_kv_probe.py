import json
import math

import pytest

from pdcluster import kv_probe


def _row(n: int, prefill_s: float, added_s: float, bytes_per_token: int = 131072,
         block: int = 64, bandwidth: float = 400e6) -> dict:
    nbytes = math.ceil(n / block) * block * bytes_per_token
    agg_ttft = prefill_s + 0.002
    return {
        "prompt_tokens": n, "ok": True, "match": True,
        "num_kv_blocks": math.ceil(n / block),
        "agg": {"ttft_s": agg_ttft, "prefill_s": prefill_s},
        "prefill": {"prefill_s": prefill_s},
        "decode": {"kv_bytes": nbytes, "xfer_s": 0.003 + nbytes / bandwidth, "xfers": 1},
        "pd_ttft_s": agg_ttft + added_s,
    }


@pytest.mark.parametrize("block", [16, 32, 64, 128])
def test_infer_block_size(block):
    rows = [_row(n, 0.01, 0.01, bytes_per_token=4096, block=block)
            for n in kv_probe.DEFAULT_LENGTHS]
    assert kv_probe.infer_block_size(rows) == (block, 4096)


def test_transfer_fit_recovers_latency_and_bandwidth():
    rows = [_row(n, 0.01, 0.01) for n in kv_probe.DEFAULT_LENGTHS]
    fit = kv_probe.fit_transfer(rows)
    assert fit["latency_ms"] == pytest.approx(3.0)
    assert fit["bandwidth_mb_per_s"] == pytest.approx(400.0)
    assert fit["r2"] == pytest.approx(1.0)


def test_break_even_and_bandwidth_to_match_prefill():
    # prefill at 10k tokens/s; disaggregation adds a constant 50 ms of TTFT
    rows = [_row(n, n * 1e-4, 0.05) for n in (100, 1000, 4000)]
    model = kv_probe.analyze({"meta": {"model": "m", "kv_buffer_device": "cuda"},
                              "rows": rows + [{"prompt_tokens": 100, "ok": False}]})
    assert model["rows_ok"] == 3 and model["rows_total"] == 4
    assert model["break_even_prompt_tokens"] == 1000  # first length with 100 ms >= 50 ms
    # 128 KiB per token x 10k tokens/s
    assert model["bandwidth_to_match_prefill_mb_per_s"] == pytest.approx(1310.72)
    first = model["per_length"][0]
    assert first["added_ttft_ms"] == pytest.approx(50.0)
    assert first["kv_blocks"] == 2 and first["matches"] == 1


def test_no_break_even_when_transfer_always_costs_more():
    rows = [_row(n, n * 1e-5, 1.0) for n in (100, 1000)]
    model = kv_probe.analyze({"meta": {}, "rows": rows})
    assert model["break_even_prompt_tokens"] is None


def test_probe_against_mock_pd(mock_pd, tmp_path, capsys):
    out = tmp_path / "kv_probe.json"
    assert kv_probe.main(["run", str(mock_pd.topology), "--out", str(out),
                          "--lengths", "64,100,600", "--repeats", "2", "--warmup", "1",
                          "--max-tokens", "4"]) == 0
    report = json.loads(out.read_text())
    assert report["meta"]["model"] == "mock-llama"
    rows = report["rows"]
    assert len(rows) == 6 and all(r["ok"] and r["match"] for r in rows)
    assert [r["num_kv_blocks"] for r in rows] == [1, 1, 2, 2, 10, 10]
    assert all(r["decode"]["xfers"] == 1 for r in rows)
    assert all(r["pd_ttft_s"] > r["agg"]["ttft_s"] for r in rows)

    assert kv_probe.main(["analyze", str(tmp_path), "--out", str(tmp_path)]) == 0
    model = json.loads((tmp_path / "kv_model.json").read_text())[0]
    assert model["block_size"] == 64
    assert model["kv_bytes_per_token"] == 131072  # the mock's Llama-3.1-8B setting
    # the mock sleeps bytes / 10 Gbit/s; HTTP overhead goes into the fitted latency
    assert 900 < model["transfer_fit"]["bandwidth_mb_per_s"] < 1600
    assert (tmp_path / "kv_probe.csv").read_text().count("\n") == 4  # header + 3 lengths
    assert "block size 64 tokens" in capsys.readouterr().out


def test_lengths_must_fit_the_model(mock_pd, tmp_path):
    with pytest.raises(SystemExit, match="exceed max_model_len"):
        kv_probe.main(["run", str(mock_pd.topology), "--out", str(tmp_path / "x.json"),
                       "--lengths", "8190"])
