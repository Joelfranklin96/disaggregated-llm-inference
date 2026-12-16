import datetime as dt

from pdcluster import runpod

NOW = dt.datetime(2026, 12, 12, 10, 0, tzinfo=dt.timezone.utc)


def test_pod_body_overrides_entrypoint_and_sets_deadline():
    body = runpod.pod_body(name="t", image="img@sha256:x", gpu_type="NVIDIA RTX A5000",
                           gpu_count=2, hours=1.5, now=NOW)
    assert body["entrypoint"] == ["/bin/bash", "-c"]
    assert "sshd" in body["cmd"][0] and body["cmd"][0].rstrip().endswith("sleep infinity")
    assert body["stopAt"] == "2026-12-12T11:30:00Z"
    assert body["gpu"] == {"id": "NVIDIA RTX A5000", "count": 2, "minCudaVersion": "13.0"}
    assert body["env"] == {"HF_TOKEN": "{{ RUNPOD_SECRET_hf_token }}"}
    assert "22/tcp" in body["ports"] and body["startSsh"] is True


def test_pod_body_without_hf_secret():
    body = runpod.pod_body(name="t", image="i", gpu_type="g", gpu_count=1, hours=1,
                           hf_secret="", now=NOW)
    assert body["env"] == {}


def test_billed_hours_capped_at_stop_deadline():
    pod = {"createdAt": "2026-12-12T10:00:00Z", "stopAt": "2026-12-12T11:00:00Z"}
    assert runpod.billed_hours(pod, now=NOW + dt.timedelta(minutes=30)) == 0.5
    assert runpod.billed_hours(pod, now=NOW + dt.timedelta(hours=5)) == 1.0


def test_versions_env_provides_pinned_image():
    env = runpod.read_env_file()
    assert env["VLLM_IMAGE"].startswith("vllm/vllm-openai@sha256:")
    assert env["VLLM_IMAGE"].endswith(env["VLLM_IMAGE_AMD64_DIGEST"])


def test_create_dry_run_makes_no_api_call(tmp_path, monkeypatch, capsys):
    monkeypatch.delenv("RUNPOD_API_KEY", raising=False)  # a real call would fail without it
    ledger = tmp_path / "ledger.csv"
    rc = runpod.main(["--ledger", str(ledger), "create", "--phase", "1",
                      "--hours", "1", "--max-rate", "0.4"])
    out = capsys.readouterr().out
    assert rc == 0 and "dry run" in out and "OK:" in out


def test_create_refused_over_budget(tmp_path, capsys):
    ledger = tmp_path / "ledger.csv"
    rc = runpod.main(["--ledger", str(ledger), "create", "--phase", "5",
                      "--hours", "20", "--max-rate", "9", "--yes"])
    assert rc == 1 and "REFUSE" in capsys.readouterr().out
