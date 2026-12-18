"""Run the public snippets from the built HTML with an installed RL4Grid."""
from pathlib import Path
import subprocess
import sys

from bs4 import BeautifulSoup

site = Path(__file__).resolve().parents[1] / "site"
tests = {
    "quickstart": ["292 True True", "80.109"],
    "policy": ["", "1.0 0.917"],
    "contract": [""],
    "rewards": ["", "480.0 0.0"],
}
if not __debug__:
    raise RuntimeError("Run with Python assertions enabled")
for name, expected in tests.items():
    page = BeautifulSoup((site / f"{name}.html").read_bytes(), "html.parser")
    blocks = page.select("pre[data-language=python] code")
    assert len(blocks) == len(expected), f"Review the code blocks on {name}"
    for code, answer in zip(blocks, expected):
        run = subprocess.run(
            [sys.executable, "-I", "-c", code.get_text()],
            check=True,
            text=True,
            stdout=subprocess.PIPE,
        )
        assert answer in run.stdout, f"{name} yielded {run.stdout}"
    print(f"Passed {len(blocks)} examples from {name}.")
