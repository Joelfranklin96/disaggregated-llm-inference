"""Output-equivalence tooling: logprob margins at the first differing token, compare mode."""

import json

import httpx
import pytest

from pdcluster import pd_smoke
from pdcluster.mock_engine import (
    completion_logprobs,
    deterministic_tokens,
    output_tokens,
    runner_up,
)
from pdcluster.pd_smoke import DEFAULT_PROMPTS, margin_summary, run_smoke, token_divergence


def side(tokens, tops):
    return {"tokens": tokens, "top_logprobs": tops}


def test_token_divergence_reports_margins_and_runner_up():
    a = side(["x", "y", "z"], [{"x": -0.1, "q": -3}, {"y": -0.5, "w": -0.6}, {"z": -0.2}])
    b = side(["x", "w", "v"], [{"x": -0.1, "q": -3}, {"w": -0.4, "y": -0.7}, {"v": -0.1}])
    d = token_divergence(a, b)
    assert d["index"] == 1 and d["a_token"] == "y" and d["b_token"] == "w"
    assert d["margin_a"] == pytest.approx(0.1)
    assert d["margin_b"] == pytest.approx(0.3)
    assert d["b_rank_in_a"] == 2
    assert token_divergence(a, a) == {"index": None}
    assert token_divergence({"text": "no logprobs"}, b) is None


def test_token_divergence_when_one_side_stops_early():
    a = side(["x", "y"], [{"x": -0.1, "q": -2}, {"y": -0.2, "w": -0.3}])
    b = side(["x"], [{"x": -0.1, "q": -2}])
    d = token_divergence(a, b)
    assert d["index"] == 1 and d["b_token"] is None and d["b_rank_in_a"] is None
    assert d["margin_a"] == pytest.approx(0.1) and d["margin_b"] is None


def test_margin_summary():
    divs = [None, {"index": None},
            {"index": 3, "margin_a": 0.5, "b_rank_in_a": 2},
            {"index": 7, "margin_a": 0.01, "b_rank_in_a": 2},
            {"index": 1, "margin_a": 4.0, "b_rank_in_a": None}]
    s = margin_summary(divs)
    assert s["diverged"] == 3
    assert s["margins_a"] == [0.01, 0.5, 4.0]
    assert s["median_margin_a"] == 0.5 and s["max_margin_a"] == 4.0
    assert s["b_chose_a_runner_up"] == 2


def test_mock_logprobs_follow_vllm_layout():
    tokens = output_tokens("p", 6, flip_from=4)
    assert tokens[:4] == deterministic_tokens("p", 4)
    assert tokens[4] == runner_up("p", 4)[0]
    lp = completion_logprobs("p", tokens, 2, as_token_ids=True)
    assert len(lp["tokens"]) == len(lp["top_logprobs"]) == len(lp["text_offset"]) == 6
    assert all(t.startswith("token_id:") for t in lp["tokens"])
    for chosen, top in zip(lp["tokens"], lp["top_logprobs"], strict=True):
        best = max(top, key=top.get)
        assert best == chosen and len(top) == 2  # greedy: the chosen token is top-1
    assert completion_logprobs("p", tokens, 1, as_token_ids=False)["top_logprobs"][0] == {
        tokens[0]: runner_up("p", 0)[1]}


def test_compare_mode_finds_flip_and_margin(mock_x2, tmp_path):
    urls = mock_x2.urls
    out = tmp_path / "c1.json"
    rc = pd_smoke.main(["--a", urls["agg-gpu0"], "--b", urls["agg-gpu1"], "--model", "mock-llama",
                        "--max-tokens", "48", "--logprobs", "2", "--reset-cache",
                        "--require-match", "--out", str(out)])
    assert rc == 2  # agg-gpu1 flips from output token 40
    report = json.loads(out.read_text())
    assert report["summary"]["num_ok"] == len(DEFAULT_PROMPTS)
    assert report["summary"]["num_match"] == 0
    for row, prompt in zip(report["results"], DEFAULT_PROMPTS, strict=True):
        d = row["divergence"]
        assert d["index"] == 40 and d["b_rank_in_a"] == 2
        assert d["margin_a"] == pytest.approx(runner_up(prompt, 40)[2])
    margins = report["summary"]["margins"]
    assert margins["diverged"] == margins["b_chose_a_runner_up"] == len(DEFAULT_PROMPTS)

    # side A replayed from the saved report (C2: same engine idle vs under load)
    out2 = tmp_path / "c2.json"
    assert pd_smoke.main(["--a-report", str(out), "--b", urls["agg-gpu0"], "--model",
                          "mock-llama", "--max-tokens", "48", "--logprobs", "2",
                          "--require-match", "--out", str(out2)]) == 0
    s2 = json.loads(out2.read_text())["summary"]
    assert s2["num_match"] == len(DEFAULT_PROMPTS) and s2["a"] == f"saved:{out}"
    assert s2["margins"]["diverged"] == 0

    table = pd_smoke.summary_table([str(out), str(out2)]).splitlines()
    n = len(DEFAULT_PROMPTS)
    assert table[1].split()[1:4] == [f"0/{n}", str(n), f"{margins['median_margin_a']:.3f}"]
    assert table[2].split()[1:3] == [f"{n}/{n}", "0"]


def test_saved_side_must_use_same_prompts(mock_x2, tmp_path):
    out = tmp_path / "c1.json"
    pd_smoke.main(["--a", mock_x2.urls["agg-gpu0"], "--b", mock_x2.urls["agg-gpu0"],
                   "--model", "mock-llama", "--max-tokens", "4", "--out", str(out)])
    sharegpt = tmp_path / "sharegpt.json"
    sharegpt.write_text(json.dumps([{"conversations": [
        {"from": "human", "value": "A different prompt from the defaults."}]}]))
    with pytest.raises(SystemExit, match="different prompts"):
        pd_smoke.main(["--a-report", str(out), "--b", mock_x2.urls["agg-gpu0"],
                       "--model", "mock-llama", "--sharegpt", str(sharegpt), "--num-prompts", "1"])


def test_pd_smoke_with_logprobs(mock_pd):
    urls = mock_pd.urls
    report = run_smoke(urls["prefill"], urls["decode"], "mock-llama", DEFAULT_PROMPTS[:2],
                       max_tokens=8, reference_url=urls["prefill"], logprobs=2)
    s = report["summary"]
    assert s["num_match"] == 2 and s["margins"]["diverged"] == 0
    row = report["results"][0]
    assert len(row["reference_logprobs"]["tokens"]) == len(row["pd_logprobs"]["tokens"]) == 8
    assert row["divergence"] == {"index": None}


def test_compare_flags_are_validated():
    with pytest.raises(SystemExit):
        pd_smoke.main(["--a", "http://x", "--a-report", "r.json", "--b", "http://y",
                       "--model", "m"])
    with pytest.raises(SystemExit):
        pd_smoke.main(["--a", "http://x", "--model", "m"])


def test_streaming_ignores_logprobs(mock_pd):
    body = {"model": "mock-llama", "prompt": "hi there", "max_tokens": 3, "stream": True,
            "logprobs": 2}
    with httpx.stream("POST", f"{mock_pd.urls['prefill']}/v1/completions", json=body) as r:
        chunks = [line for line in r.iter_lines() if line.startswith("data: {")]
    assert all(json.loads(c[6:])["choices"][0]["logprobs"] is None for c in chunks)
