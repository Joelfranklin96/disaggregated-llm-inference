from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
BASH_READ = sorted(ROOT.glob("scripts/*.sh")) + [ROOT / "configs" / "versions.env"]


@pytest.mark.parametrize("path", BASH_READ, ids=lambda p: p.name)
def test_bash_inputs_use_lf(path):
    # bash on GPU hosts fails on CRLF; editors on Windows can introduce it.
    assert b"\r" not in path.read_bytes()
