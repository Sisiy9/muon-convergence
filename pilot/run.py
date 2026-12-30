"""Run the original 300-step, 4-layer pilot on the same source text as the main trial."""

from pathlib import Path
import shutil
import subprocess
import sys

p = Path(__file__).resolve().parent
if not (p / "input.txt").is_file():
    shutil.copyfile(p.parent / "input.txt", p / "input.txt")
subprocess.run(
    [sys.executable, str(p / "muon_lab.py"), "--cpu", "--train", "--threads", "1"], check=True
)
