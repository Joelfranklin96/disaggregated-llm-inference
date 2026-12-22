"""Assemble the dependency-free portfolio and selected, unchanged benchmark figures."""

import argparse
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
SITE_FILES = (
    "index.html",
    "styles.css",
    "benchmarks.js",
    "mark.svg",
    "media/prefill-decode.webp",
)
PLOTS = {
    "phase3-p99-itl.png": "phase3/Llama-3.1-8B-Instruct/p99_itl_ms.png",
    "phase4-attainment.png": "phase4/attainment_Llama-3.1-8B-Instruct.png",
    "phase4-slo.png": "phase4/slo_map_Llama-3.1-8B-Instruct_absolute.png",
    "kv_transfer_comparison.png": "phase7/kv_transfer_comparison.png",
    "phase5-slo.png": "phase5/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png",
    "four_gpu_tradeoff.png": "phase7/four_gpu_tradeoff.png",
    "phase6-slo.png": "phase6/goodput/slo_map_Llama-3.1-8B-Instruct_absolute.png",
}


def build(out: Path) -> None:
    files = {Path(name): ROOT / "site" / name for name in SITE_FILES}
    files.update(
        {Path("assets") / name: ROOT / "results" / plot for name, plot in PLOTS.items()}
    )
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
