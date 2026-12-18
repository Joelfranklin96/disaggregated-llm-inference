"""End-to-end P/D flow on mock engines started by the real launcher."""

import json

import httpx

from pdcluster.pd_smoke import DEFAULT_PROMPTS, count_block_ids, run_smoke
from pdcluster.protocol import prefill_body


def test_pd_outputs_match_aggregated(mock_pd):
    urls = mock_pd.urls
    report = run_smoke(urls["prefill"], urls["decode"], "mock-llama",
                       DEFAULT_PROMPTS, max_tokens=8, reference_url=urls["prefill"])
    s = report["summary"]
    assert s["num_ok"] == s["num_match"] == len(DEFAULT_PROMPTS)
    long_prompt = report["results"][-1]
    assert long_prompt["num_kv_blocks"] > 10


def test_count_block_ids_handles_vllm_nesting():
    assert count_block_ids([[3, 4, 5]]) == 3
    assert count_block_ids([[0], [1, 2]]) == 3
    assert count_block_ids([7, 8]) == 2
    assert count_block_ids(None) == 0


def test_decode_fails_on_unknown_lease(mock_pd):
    urls = mock_pd.urls
    request = {"model": "mock-llama", "prompt": "hello world", "max_tokens": 4}
    with httpx.Client(timeout=10) as client:
        p = client.post(f"{urls['prefill']}/v1/completions", json=prefill_body(request)).json()
        p["kv_transfer_params"]["remote_request_id"] = "bogus"
        d = client.post(f"{urls['decode']}/v1/completions",
                        json={**request, "kv_transfer_params": p["kv_transfer_params"]})
        assert d.status_code == 500
        metrics = client.get(f"{urls['decode']}/metrics").text
        assert ('vllm:nixl_num_failed_transfers_total{engine="0",model_name="mock-llama"} 1.0'
                in metrics)


def test_role_enforcement_and_metrics(mock_pd):
    urls = mock_pd.urls
    request = {"model": "mock-llama", "prompt": "hi", "max_tokens": 2}
    with httpx.Client(timeout=10) as client:
        r = client.post(f"{urls['decode']}/v1/completions", json=prefill_body(request))
        assert r.status_code == 400
        text = client.get(f"{urls['prefill']}/metrics").text
        for name in ("vllm:num_requests_running", "vllm:num_requests_waiting",
                     "vllm:kv_cache_usage_perc", "vllm:time_to_first_token_seconds_bucket"):
            assert name in text


def test_router_streams_pd_completion_with_usage(mock_pd):
    """The request `vllm bench serve` sends, through vLLM's toy proxy to the mock P/D pair."""
    body = {"model": "mock-llama", "prompt": "one two three four five", "max_tokens": 5,
            "stream": True, "stream_options": {"include_usage": True}}
    with httpx.Client(timeout=10) as client:
        with client.stream("POST", f"{mock_pd.urls['router']}/v1/completions", json=body) as r:
            r.raise_for_status()
            events = [line.removeprefix("data: ") for line in r.iter_lines()
                      if line.startswith("data: ")]
        decode_metrics = client.get(f"{mock_pd.urls['decode']}/metrics").text
    assert events[-1] == "[DONE]"
    chunks = [json.loads(e) for e in events[:-1]]
    assert sum(1 for c in chunks if c["choices"]) == 5
    assert chunks[-1]["usage"] == {"prompt_tokens": 5, "completion_tokens": 5,
                                   "total_tokens": 10}
    # one KV read of one 64-token block: 64 x 131072 bytes
    assert 'vllm:nixl_bytes_transferred_sum{engine="0",model_name="mock-llama"} 8.388608e+06' \
        in decode_metrics
