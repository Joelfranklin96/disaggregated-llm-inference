"""UCX_PROTO_INFO parsing and transport verification (layout copied from Phase 3 engine logs)."""

import json
import math

from pdcluster import transport

P = "[1797640206.244615] [5a4d96cdb583:10735:2]   "
Q = "[1797640208.561396] [5a4d96cdb583:10735:3]   "
S = "[1797640014.360891] [5a4d96cdb583:10735:0]   "
C = "[1797640213.121691] [5a4d96cdb583:10735:5]   "
DECODE_LOG = f"""\
(EngineCore pid=10735) INFO 12-19 00:26:53 [base_worker.py:774] Initializing NIXL wrapper
{S}+---------------+-------------+----------------------------+
{S}| af63b1f5-3db8-4ee8-bbb8-bb4b1a2 self cfg#0               |
{S}| remote memory read by ucp_get* into host memory from host |
{S}+---------------+-------------+----------------------------+
{S}|     Range     | Description |           Config           |
{S}+---------------+-------------+----------------------------+
{S}| 0..4294967295 | short       | cuda_copy/cuda             |
{S}+---------------+-------------+----------------------------+
{P}+--------+--------------------+----------------------------------+
{P}| af63b1f5-3db8-4ee8-bbb8-bb4b1a2 intra-node cfg#1               |
{P}| remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda |
{Q}+--------+--------------------+----------------------------------+
{P}+--------+--------------------+----------------------------------+
{P}| Range  |    Description     |              Config              |
{P}+--------+--------------------+----------------------------------+
{P}| 0..inf | software emulation | tcp/eth0                         |
{P}+--------+--------------------+----------------------------------+
{Q}| af63b1f5-3db8-4ee8-bbb8-bb4b1a2 intra-node cfg#1               |
{Q}| remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda |
{Q}| Range  |    Description     |              Config              |
{Q}| 0..inf | software emulation | tcp/eth0                         |
{Q}| af63b1f5-3db8-4ee8-bbb8-bb4b1a2 intra-node cfg#1      |
{Q}| active message by ucp_am_send* from host memory |
{Q}|   1..65528 | zero-copy            | tcp/eth0    |
{C}| af63b1f5-3d(APIServer pid=10536) INFO 12-19 00:30:13 [loggers.py:347] Engine 000: Running: 0
INFO:     127.0.0.1:34136 - "POST /v1/completions HTTP/1.1" 200 OK
"""


def write_logs(tmp_path, decode=DECODE_LOG):
    engines = tmp_path / "engines"
    engines.mkdir()
    (engines / "decode-0.log").write_text(decode)
    (engines / "prefill-0.log").write_text("no UCX tables here\n")
    return engines


def probe_report(bytes_per_token=131072, bandwidth=400e6, ok=True):
    rows = []
    for n in (64, 100, 256, 600, 1024):
        nbytes = math.ceil(n / 64) * 64 * bytes_per_token
        rows.append({"prompt_tokens": n, "ok": ok, "num_kv_blocks": math.ceil(n / 64),
                     "agg": {"ttft_s": 0.01}, "prefill": {"prefill_s": 0.01},
                     "decode": {"kv_bytes": nbytes, "xfer_s": 0.002 + nbytes / bandwidth}})
    return {"meta": {"model": "m", "kv_buffer_device": "cuda", "topology": "t"}, "rows": rows}


def test_parse_tables_groups_interleaved_lines_by_prefix():
    rows = transport.parse_tables(DECODE_LOG.splitlines())
    reads = transport.kv_read_paths(rows)
    key = ("remote memory read by ucp_get*(multi) into cuda/GPU0 from cuda", "0..inf",
           "software emulation", "tcp/eth0")
    assert reads == {key: 2}  # the self endpoint's READ and the active messages are excluded
    am = [r for r in rows if r["op"].startswith("active message")]
    assert am == [{"kind": "intra-node", "op": "active message by ucp_am_send* from host memory",
                   "range": "1..65528", "desc": "zero-copy", "config": "tcp/eth0",
                   "pid": "10735"}]


def test_verify_passes_when_path_and_bytes_match(tmp_path):
    engines = write_logs(tmp_path)
    v = transport.verify([str(engines)], r"^tcp/(?!lo$)", probe_report(), 131072, "T0")
    assert v["verified"] and v["path_ok"] and v["bytes_ok"] and v["software_emulation"]
    assert v["transports"] == ["tcp/eth0"]
    assert round(v["bandwidth_mb_per_s"]) == 400
    text = transport.render(v)
    assert "VERIFIED" in text and "tcp/eth0" in text and "400 MB/s" in text


def test_verify_fails_on_wrong_path_bytes_or_missing_tables(tmp_path):
    engines = write_logs(tmp_path)
    assert not transport.verify([str(engines)], r"^tcp/lo$", probe_report(), 131072)["verified"]
    v = transport.verify([str(engines)], r"^tcp/", probe_report(bytes_per_token=32768), 131072)
    assert v["path_ok"] and v["bytes_ok"] is False and not v["verified"]
    empty = tmp_path / "mock"
    empty.mkdir()
    (empty / "decode-0.log").write_text("mock engine log\n")
    v = transport.verify([str(empty)], r"^tcp/", probe_report(), 131072)
    assert v["transports"] == [] and not v["verified"]
    assert "none found" in transport.render(v)


def test_multi_lane_config_lists_every_transport(tmp_path):
    log = DECODE_LOG.replace("| 0..inf | software emulation | tcp/eth0                         |",
                             "| 0..inf | zero-copy | 50% on cuda_ipc/cuda and 50% on tcp/eth0 |")
    v = transport.verify([str(write_logs(tmp_path, log))], r"^cuda_ipc/", probe_report(), 131072)
    assert v["transports"] == ["cuda_ipc/cuda", "tcp/eth0"] and not v["path_ok"]


def test_cli_verify_and_fastest(tmp_path, capsys):
    engines = write_logs(tmp_path)
    files = []
    for name, bw in (("T0", 400e6), ("T1", 900e6), ("T2", 5000e6)):
        probe = tmp_path / f"{name}.json"
        probe.write_text(json.dumps(probe_report(bandwidth=bw)))
        expect = r"^cuda_ipc/" if name == "T2" else r"^tcp/"  # T2 fails: it used TCP
        rc = transport.main(["verify", str(engines), "--expect", expect, "--kv-probe",
                             str(probe), "--bytes-per-token", "131072", "--name", name,
                             "--out", str(tmp_path / name)])
        assert rc == (1 if name == "T2" else 0)
        assert (tmp_path / name / "transport.txt").exists()
        files.append(str(tmp_path / name / "transport.json"))
    capsys.readouterr()
    assert transport.main(["fastest", *files]) == 0
    assert capsys.readouterr().out.strip() == "T1"
    assert transport.main(["fastest", files[2]]) == 1
