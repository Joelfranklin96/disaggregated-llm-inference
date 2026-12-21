"""Assemble the dependency-free portfolio site and its three measured figures."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE_FILES = ("index.html", "styles.css", "benchmarks.js", "mark.svg")
PLOTS = (
    "phase7/four_gpu_tradeoff.png",
    "phase7/kv_transfer_comparison.png",
    "phase6/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png",
)


def build(out: Path) -> None:
    files = {Path(name): ROOT / "site" / name for name in SITE_FILES}
    files.update({Path("assets") / Path(plot).name: ROOT / "results" / plot for plot in PLOTS})
    missing = [source.relative_to(ROOT) for source in files.values() if not source.is_file()]
    if missing:
        raise FileNotFoundError(f"Missing Pages inputs: {', '.join(map(str, missing))}")
    extra = {path.relative_to(out) for path in out.rglob("*") if path.is_file()} - files.keys()
    if extra:
        names = ", ".join(sorted(map(str, extra)))
        raise ValueError(f"Pages output must not contain unrelated files: {names}")
    for dest, source in files.items():
        target = out / dest
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(source, target)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=ROOT / "build" / "pages")
    args = parser.parse_args()
    try:
        build(args.out)
    except (OSError, ValueError) as error:
        parser.exit(1, f"{error}\n")
    print(f"Built GitHub Pages site at {args.out.resolve()}")


if __name__ == "__main__":
    main()
