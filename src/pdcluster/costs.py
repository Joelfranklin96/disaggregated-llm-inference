"""Project spend ledger with a hard $100 budget guard.

    pdcluster-costs check --rate 0.54 --hours 1.0          # before renting; exit 1 if over budget
    pdcluster-costs add --phase 1 --provider runpod --resource "2x A5000" --rate 0.54 --hours 0.8
    pdcluster-costs summary
"""

from __future__ import annotations

import argparse
import csv
import datetime as dt
import sys
from collections import defaultdict
from pathlib import Path

BUDGET_USD = 100.0
CONTINGENCY_USD = 25.0
DEFAULT_LEDGER = Path(__file__).resolve().parents[2] / "costs" / "ledger.csv"
FIELDS = ["date", "phase", "provider", "resource", "rate_usd_per_hr", "hours", "cost_usd", "notes"]


def read_ledger(path: Path) -> list[dict[str, str]]:
    if not path.exists():
        return []
    with path.open(newline="") as f:
        return list(csv.DictReader(f))


def total_spent(rows: list[dict[str, str]]) -> float:
    return sum(float(r["cost_usd"]) for r in rows)


def check(spent: float, projected: float) -> tuple[int, str]:
    after = spent + projected
    remaining = BUDGET_USD - after
    msg = (f"spent ${spent:.2f} + projected ${projected:.2f} = ${after:.2f}; "
           f"remaining ${remaining:.2f}")
    if after > BUDGET_USD:
        return 1, f"REFUSE: exceeds ${BUDGET_USD:.0f} budget. {msg}"
    if remaining < CONTINGENCY_USD:
        return 0, f"WARN: dips into the ${CONTINGENCY_USD:.0f} contingency. {msg}"
    return 0, f"OK: {msg}"


def cmd_check(args: argparse.Namespace) -> int:
    code, msg = check(total_spent(read_ledger(args.ledger)), args.rate * args.hours)
    print(msg)
    return code


def cmd_add(args: argparse.Namespace) -> int:
    cost = args.cost if args.cost is not None else round(args.rate * args.hours, 4)
    args.ledger.parent.mkdir(parents=True, exist_ok=True)
    new = not args.ledger.exists()
    with args.ledger.open("a", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        if new:
            writer.writeheader()
        writer.writerow({
            "date": dt.date.today().isoformat(), "phase": args.phase,
            "provider": args.provider, "resource": args.resource,
            "rate_usd_per_hr": args.rate, "hours": args.hours,
            "cost_usd": cost, "notes": args.notes,
        })
    return cmd_summary(args)


def cmd_summary(args: argparse.Namespace) -> int:
    rows = read_ledger(args.ledger)
    by_phase: dict[str, float] = defaultdict(float)
    for r in rows:
        by_phase[r["phase"]] += float(r["cost_usd"])
    for phase in sorted(by_phase):
        print(f"phase {phase:>8}: ${by_phase[phase]:7.2f}")
    spent = total_spent(rows)
    print(f"total spent   : ${spent:7.2f} of ${BUDGET_USD:.0f}")
    print(f"remaining     : ${BUDGET_USD - spent:7.2f} "
          f"(contingency reserve ${CONTINGENCY_USD:.0f})")
    return 0


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="pdcluster-costs", description=__doc__,
                                     formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--ledger", type=Path, default=DEFAULT_LEDGER)
    sub = parser.add_subparsers(dest="cmd", required=True)

    p = sub.add_parser("check", help="test a planned rental against the budget")
    p.add_argument("--rate", type=float, required=True, help="USD per hour (all resources)")
    p.add_argument("--hours", type=float, required=True)
    p.set_defaults(func=cmd_check)

    p = sub.add_parser("add", help="record actual spend")
    p.add_argument("--phase", required=True)
    p.add_argument("--provider", required=True)
    p.add_argument("--resource", required=True)
    p.add_argument("--rate", type=float, required=True)
    p.add_argument("--hours", type=float, required=True)
    p.add_argument("--cost", type=float, help="actual billed cost, if it differs from rate*hours")
    p.add_argument("--notes", default="")
    p.set_defaults(func=cmd_add)

    p = sub.add_parser("summary")
    p.set_defaults(func=cmd_summary)

    args = parser.parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
