import csv
import json
import math
from pathlib import Path

import pytest

from pdcluster import bench

MODEL = "org/Model-8B"


def request(ttft: float, gaps: list[float], tokens: int | None = None,
            error: str = "") -> dict:
    """One request as `vllm bench serve` records it; ``tokens`` above len(gaps) + 1 means
    some streamed chunks carried several tokens."""
    if error:
        return {"ttft": 0.0, "itl": [], "latency": 0.0, "output_len": 0, "error": error}
    return {"ttft": ttft, "itl": gaps, "latency": ttft + sum(gaps),
            "output_len": tokens or len(gaps) + 1, "error": ""}


def write_point(root: Path, config: str, workload: str, rate: float, reqs: list[dict],
                mode: str = "aggregated", duration: float = 10.0) -> None:
    point = root / config / ("probe" if math.isinf(rate) else "sweep") / workload / \
        f"rate={bench.fmt_rate(rate)}"
    point.mkdir(parents=True)
    (point / "bench.json").write_text(json.dumps({
        "model_id": MODEL, "mode": mode, "workload": workload, "label": workload,
        "request_rate": rate, "duration": duration,
        "request_throughput": len(reqs) / duration,
        "ttfts": [r["ttft"] for r in reqs], "itls": [r["itl"] for r in reqs],
        "latencies": [r["latency"] for r in reqs],
        "output_lens": [r["output_len"] for r in reqs],
        "errors": [r["error"] for r in reqs]}))


def test_attainment_tpot_vs_worst_gap(tmp_path):
    write_point(tmp_path, "agg", "w", 1.0, [
        request(0.1, [0.02, 0.02, 0.02]),        # meets everything
        request(0.1, [0.01, 0.01, 0.16]),        # TPOT 60 ms, one 160 ms stall
        request(0.1, [0.03, 0.03], tokens=5),    # merged chunks: TPOT 15 ms, mean gap 30 ms
        request(0.1, []),                        # single token: no gaps, meets token criteria
        request(0.9, [0.02]),                    # TTFT too slow
        request(0, [], error="timeout"),         # failed: never meets
    ])
    p = bench.load_point(next(tmp_path.rglob("bench.json")))
    assert p.config == "agg" and p.workload == "w" and p.rate == 1.0
    assert p.tpot[1] == pytest.approx(0.06) and p.worst_gap[1] == pytest.approx(0.16)
    assert p.tpot[2] == pytest.approx(0.015) and p.worst_gap[2] == pytest.approx(0.03)
    assert p.tpot[3] == 0.0 and p.worst_gap[3] == 0.0
    assert math.isinf(p.ttft[5])

    a = bench.attainment(p, ttft_s=0.5, gap_s=0.025)
    assert a["ttft"] == pytest.approx(4 / 6)
    assert a["tpot"] == pytest.approx(3 / 6)        # requests 0, 2, 3
    assert a["worst_gap"] == pytest.approx(2 / 6)   # requests 0, 3
    a = bench.attainment(p, ttft_s=0.5, gap_s=0.1)
    assert a["tpot"] == pytest.approx(4 / 6)        # request 1's 60 ms TPOT now passes
    assert a["worst_gap"] == pytest.approx(3 / 6)   # its 160 ms stall still fails


def test_max_rate_interpolates_first_crossing():
    rates = [1.0, 2.0, 3.0]
    assert bench.max_rate(rates, [1.0, 0.95, 0.85]) == (pytest.approx(2.5), "bracketed", True)
    assert bench.max_rate(rates, [0.9, 0.5, 0.2]) == (1.0, "bracketed", True)
    # attainment recovers above the target after the first miss: flagged
    assert bench.max_rate(rates, [0.95, 0.85, 0.92])[1:] == ("bracketed", False)


def test_max_rate_not_bracketed():
    assert bench.max_rate([1.0, 2.0], [0.99, 0.95]) == (2.0, "above", True)
    assert bench.max_rate([1.0, 2.0], [0.8, 0.5]) == (1.0, "below", True)
    assert bench.max_rate([1.0, 2.0], [0.8, 0.95]) == (1.0, "below", False)


def test_rate_bounds_and_winner():
    assert bench.rate_bounds(2.0, "bracketed") == (2.0, 2.0)
    assert bench.rate_bounds(1.0, "below") == (0.0, 1.0)
    assert bench.rate_bounds(1.0, "above") == (1.0, math.inf)

    assert bench.winner({"agg": (2.0, 2.0), "pd": (1.0, 1.2)}) == "agg"
    assert bench.winner({"agg": (0.0, 0.5), "pd": (0.8, 0.8)}) == "pd"
    assert bench.winner({"agg": (0.0, 1.0), "pd": (0.6, 0.6)}) == "undetermined"
    assert bench.winner({"agg": (2.0, 2.0), "pd": (1.0, math.inf)}) == "undetermined"
    assert bench.winner({"agg": (0.0, 1.0), "pd": (0.0, 0.4)}) == "none"
    assert bench.winner({"agg": (2.0, 2.0)}) == "n/a"


def test_scaled_grid_uses_lowest_rate_aggregated_point(tmp_path):
    write_point(tmp_path, "agg", "w", 2.0, [request(0.4, [0.04, 0.04])] * 3)
    write_point(tmp_path, "agg", "w", 1.0, [request(0.2, [0.01, 0.02, 0.03])] * 3)
    write_point(tmp_path, "pd", "w", 0.5, [request(0.05, [0.005])] * 3, mode="disaggregated")
    points, _ = bench.find_points([str(tmp_path)])
    slos = bench.slo_grids(points)[(MODEL, "w")]
    absolute = [s for s in slos if s["grid"] == "absolute"]
    scaled = [s for s in slos if s["grid"] == "scaled"]
    assert len(absolute) == len(bench.TTFT_SLOS_S) * len(bench.GAP_SLOS_MS)
    assert len(scaled) == len(bench.SLO_SCALES) ** 2
    s = next(s for s in scaled if s["ttft_x"] == 2.0 and s["gap_x"] == 10.0)
    assert s["ttft_s"] == pytest.approx(0.4) and s["gap_s"] == pytest.approx(0.2)


def test_duplicate_points_rejected(tmp_path):
    write_point(tmp_path / "a", "agg", "w", 1.0, [request(0.1, [0.01])])
    write_point(tmp_path / "b", "agg", "w", 1.0, [request(0.1, [0.01])])
    with pytest.raises(SystemExit, match="several points"):
        bench.find_points([str(tmp_path)])


def test_goodput_cli(tmp_path, capsys):
    runs = tmp_path / "runs"
    fast, stalled = request(0.1, [0.02] * 4), request(0.1, [0.02, 0.02, 0.3, 0.02])
    # aggregated: low TTFT, but stalls in 2 of 10 requests at every rate
    for rate in (1.0, 2.0, 4.0):
        write_point(runs, "agg", "w", rate, [fast] * 8 + [stalled] * 2)
    write_point(runs, "agg", "w", math.inf, [fast] * 10)
    # P/D: no stalls; TTFT degrades above 1 req/s
    write_point(runs, "pd", "w", 0.5, [request(0.3, [0.02] * 4)] * 10, mode="disaggregated")
    write_point(runs, "pd", "w", 1.0, [request(0.3, [0.02] * 4)] * 10, mode="disaggregated")
    write_point(runs, "pd", "w", 1.5, [request(0.3, [0.02] * 4)] * 5
                + [request(3.0, [0.02] * 4)] * 5, mode="disaggregated")

    out = tmp_path / "out"
    assert bench.main(["goodput", str(runs), "--out", str(out)]) == 0
    stdout = capsys.readouterr().out
    assert "scored 6 points (skipped 1 rate=inf capacity probes)" in stdout

    with (out / "goodput.csv").open() as f:
        points = list(csv.DictReader(f))
    with (out / "max_rate.csv").open() as f:
        rates = list(csv.DictReader(f))
    n_slos = len(bench.TTFT_SLOS_S) * len(bench.GAP_SLOS_MS) + len(bench.SLO_SCALES) ** 2
    assert len(points) == 6 * n_slos
    assert len(rates) == 2 * n_slos

    def cell(config: str, ttft_ms: float, gap_ms: float) -> dict:
        return next(r for r in rates if r["config"] == config and r["grid"] == "absolute"
                    and float(r["ttft_slo_ms"]) == ttft_ms and float(r["gap_slo_ms"]) == gap_ms)

    # TTFT <= 1 s, gap <= 200 ms: agg's stalls only break the worst-gap criterion
    agg, pd = cell("agg", 1000, 200), cell("pd", 1000, 200)
    assert (agg["max_rate_tpot"], agg["status_tpot"]) == ("4.0", "above")
    assert (agg["max_rate_worst_gap"], agg["status_worst_gap"]) == ("1.0", "below")
    assert agg["rates"] == "1 2 4"
    # P/D: 100% at 1.0, 50% at 1.5 -> 90% crossed at 1.0 + 0.1 / 0.5 * 0.5 = 1.1
    assert (pd["max_rate_worst_gap"], pd["status_worst_gap"]) == ("1.1", "bracketed")
    assert agg["winner_tpot"] == "agg"
    assert agg["winner_worst_gap"] == pd["winner_worst_gap"] == "pd"
    assert "pd wins at TTFT <= 1000 ms, worst_gap <= 200 ms: agg <1, pd 1.1" in stdout

    row = next(p for p in points if p["config"] == "agg" and p["request_rate"] == "2.0"
               and p["grid"] == "absolute" and float(p["ttft_slo_ms"]) == 1000
               and float(p["gap_slo_ms"]) == 200)
    assert (row["attainment_tpot"], row["attainment_worst_gap"]) == ("1.0", "0.8")
    assert row["goodput_worst_gap"] == "0.8"  # 8 requests in 10 s
