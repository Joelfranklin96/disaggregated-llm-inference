"""Which transport carried the KV: UCX_PROTO_INFO tables in engine logs, checked per variant.

With UCX_PROTO_INFO=y, UCX prints a table for each protocol it selects, e.g.

    [1797640206.244615] [host:10735:2]   | af63b1f5-3db8-... intra-node cfg#1         |
    [1797640206.244615] [host:10735:2]   | remote memory read by ucp_get*(multi) into cuda/GPU0 |
    [1797640206.244615] [host:10735:2]   | Range  |    Description     |      Config      |
    [1797640206.244615] [host:10735:2]   | 0..inf | software emulation | tcp/eth0         |

NIXL moves the KV as a READ issued by the decode engine (``ucp_get``), so the KV path is the
set of "remote memory read" rows on endpoints to another process (not ``self``). Lines from
several processes interleave, and other output can cut a line short, so a row is attributed
to the table title last seen with the same ``[timestamp] [host:pid:thread]`` prefix.

`verify` combines that path with a kv_probe.json (KV bytes per token, transfer-time fit) and
writes transport.txt and transport.json; a variant is verified when every READ transport
matches the expected pattern and the bytes per token match the model. `fastest` picks the
verified variant with the highest fitted bandwidth.

    pdcluster-transport verify runs/S/M/T1/engines --expect '^tcp/lo$' \
        --kv-probe runs/S/M/T1/kv_probe.json --bytes-per-token 131072 --name T1 --out runs/S/M/T1
    pdcluster-transport fastest runs/S/M/T*/transport.json
"""

from __future__ import annotations

import argparse
import json
import re
from collections import Counter
from pathlib import Path
from typing import Any

from pdcluster import kv_probe

LINE = re.compile(r"^\[(?P<ts>\d+\.\d+)\] \[(?P<who>[^\]]+)\]\s+(?P<body>[|+].*)$")
TITLE = re.compile(r"^\|\s*\S+\s+(?P<kind>self|intra-node|inter-node)\s+cfg#\d+\s*\|")
TEXT = re.compile(r"^\|\s*(?P<text>[^|]*?)\s*\|\s*$")
ROW = re.compile(r"^\|\s*(?P<range>\d+(?:\.\.(?:\d+|inf))?)\s*\|\s*(?P<desc>[^|]+?)\s*\|"
                 r"\s*(?P<config>[^|]+?)\s*\|\s*$")
TRANSPORT = re.compile(r"[a-z][a-z0-9_]*/[A-Za-z0-9_.:\[\]-]+")


def parse_tables(lines: list[str]) -> list[dict[str, str]]:
    """One record per protocol row: endpoint kind, operation, size range, method, config."""
    open_tables: dict[str, dict[str, str | None]] = {}
    rows = []
    for line in lines:
        m = LINE.match(line.rstrip("\n"))
        if not m:
            continue
        key, body = f"{m['ts']} {m['who']}", m["body"]
        if t := TITLE.match(body):
            open_tables[key] = {"kind": t["kind"], "op": None}
            continue
        table = open_tables.get(key)
        if table is None:
            continue
        if r := ROW.match(body):
            if table["op"]:
                rows.append({"kind": table["kind"], "op": table["op"], "range": r["range"],
                             "desc": r["desc"], "config": r["config"],
                             "pid": m["who"].split(":")[1].strip()})
        elif (t := TEXT.match(body)) and table["op"] is None and t["text"] != "Range":
            table["op"] = t["text"]
    return rows


def kv_read_paths(rows: list[dict[str, str]]) -> Counter[tuple[str, str, str, str]]:
    """(operation, range, method, config) of every READ to another process, with counts."""
    return Counter((r["op"], r["range"], r["desc"], r["config"]) for r in rows
                   if r["kind"] != "self" and "memory read" in r["op"])


def log_files(paths: list[str]) -> list[Path]:
    found = []
    for p in map(Path, paths):
        found += [p] if p.is_file() else sorted(p.glob("*.log"))
    return found


def verify(paths: list[str], expect: str, report: dict[str, Any] | None = None,
           bytes_per_token: float | None = None, name: str | None = None) -> dict[str, Any]:
    rows = []
    for f in log_files(paths):
        rows += parse_tables(f.read_text(errors="replace").splitlines())
    reads = kv_read_paths(rows)
    transports = sorted({t for (_, _, _, config) in reads for t in TRANSPORT.findall(config)})
    pattern = re.compile(expect)
    path_ok = bool(transports) and all(pattern.search(t) for t in transports)
    out: dict[str, Any] = {
        "name": name, "expect": expect, "logs": [str(f) for f in log_files(paths)],
        "read_paths": [{"op": op, "range": rng, "desc": desc, "config": cfg, "tables": n}
                       for (op, rng, desc, cfg), n in sorted(reads.items())],
        "transports": transports, "path_ok": path_ok,
        "software_emulation": any(desc == "software emulation" for (_, _, desc, _) in reads),
    }
    model = kv_probe.analyze(report) if report else {}
    fit = model.get("transfer_fit") or {}
    measured = model.get("kv_bytes_per_token")
    bytes_ok = None
    if bytes_per_token and measured:
        bytes_ok = abs(measured - bytes_per_token) <= 0.01 * bytes_per_token
    out.update({
        "model": model.get("model"), "topology": model.get("topology"),
        "kv_buffer_device": model.get("kv_buffer_device"),
        "rows_ok": model.get("rows_ok"), "rows_total": model.get("rows_total"),
        "kv_bytes_per_token": measured, "expected_bytes_per_token": bytes_per_token,
        "bytes_ok": bytes_ok,
        "bandwidth_mb_per_s": fit.get("bandwidth_mb_per_s"),
        "latency_ms": fit.get("latency_ms"), "r2": fit.get("r2"),
    })
    out["verified"] = bool(path_ok and bytes_ok is not False and out["bandwidth_mb_per_s"])
    return out


def render(v: dict[str, Any]) -> str:
    lines = [f"variant {v['name'] or '-'} ({v['topology'] or '?'}, KV buffer "
             f"{v['kv_buffer_device'] or '?'}): {'VERIFIED' if v['verified'] else 'NOT VERIFIED'}",
             f"expected READ transport: {v['expect']}",
             "KV READ protocols chosen by UCX (operation | size range | method | config):"]
    lines += [f"  {p['op']} | {p['range']} | {p['desc']} | {p['config']}  ({p['tables']} tables)"
              for p in v["read_paths"]] or ["  none found (no UCX_PROTO_INFO READ tables)"]
    lines.append(f"transports: {', '.join(v['transports']) or '-'}; path "
                 f"{'matches' if v['path_ok'] else 'does NOT match'}")
    if v["kv_bytes_per_token"]:
        lines.append(f"KV bytes/token: {v['kv_bytes_per_token']:.0f} (expected "
                     f"{v['expected_bytes_per_token'] or '-'}): "
                     f"{ {True: 'ok', False: 'MISMATCH', None: 'not checked'}[v['bytes_ok']] }")
    if v["bandwidth_mb_per_s"]:
        lines.append(f"transfer fit: {v['latency_ms']:.1f} ms + bytes / "
                     f"{v['bandwidth_mb_per_s']:.0f} MB/s (r^2 {v['r2']:.3f}; "
                     f"{v['rows_ok']}/{v['rows_total']} probe requests ok)")
    else:
        lines.append("transfer fit: none (no successful kv_probe transfers)")
    return "\n".join(lines) + "\n"


def cmd_verify(args: argparse.Namespace) -> int:
    report = json.loads(Path(args.kv_probe).read_text()) if args.kv_probe else None
    v = verify(args.paths, args.expect, report, args.bytes_per_token, args.name)
    text = render(v)
    print(text, end="")
    if args.out:
        out = Path(args.out)
        out.mkdir(parents=True, exist_ok=True)
        (out / "transport.txt").write_text(text)
        (out / "transport.json").write_text(json.dumps(v, indent=2))
    return 0 if v["verified"] else 1


def cmd_fastest(args: argparse.Namespace) -> int:
    variants = [json.loads(Path(f).read_text()) for f in args.files]
    ok = [v for v in variants if v.get("verified")]
    if not ok:
        print("no verified variant")
        return 1
    best = max(ok, key=lambda v: v["bandwidth_mb_per_s"])
    print(best["name"])
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-transport", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("verify", help="KV READ path from engine logs, checked against --expect")
    p.add_argument("paths", nargs="+", help="engine log files or directories of *.log")
    p.add_argument("--expect", required=True,
                   help="regex every READ transport must match, e.g. '^tcp/lo$'")
    p.add_argument("--kv-probe", help="kv_probe.json from the same engines")
    p.add_argument("--bytes-per-token", type=float, help="the model's KV bytes per token")
    p.add_argument("--name", help="variant name, e.g. T1")
    p.add_argument("--out", help="directory for transport.txt and transport.json")
    p.set_defaults(func=cmd_verify)

    p = sub.add_parser("fastest", help="print the verified variant with the highest bandwidth")
    p.add_argument("files", nargs="+", help="transport.json files")
    p.set_defaults(func=cmd_fastest)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    raise SystemExit(main())
