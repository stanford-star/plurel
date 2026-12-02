"""Run a set of example scripts, each in its own isolated, single-threaded process with the Python
running this script, from its own temporary directory, as many at once as this process may use
CPUs: the plurel it imports is whichever that Python has installed, an editable checkout or a
wheel. `recipes` (the default) runs the concept examples and domain recipes; `analyses` runs the
analyses and figures, small (PLUREL_QUICK=1), and realism.py's self-test; `all` runs both. Exits
non-zero if any script fails."""

import os
import subprocess
import sys
import tempfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

examples = Path(__file__).resolve().parents[1] / "examples"
SETS = {"recipes": ("concepts", "generation"), "analyses": ("analysis", "figures")}
SINGLE = {name: "1" for name in ("OMP_NUM_THREADS", "OPENBLAS_NUM_THREADS", "MKL_NUM_THREADS")}


def scripts(name: str) -> list[list]:
    """The commands of one set, a script and its flags each."""
    runs = []
    for directory in SETS[name]:
        found = sorted(p for p in (examples / directory).glob("*.py") if not p.name.startswith("_"))
        if not found:
            sys.exit(f"no examples found in examples/{directory}")
        runs.extend([p] for p in found)
    if name == "analyses":
        runs.append([examples / "reference" / "realism.py", "--self-test"])
    return runs


def run(scratch: str, script: Path, *flags: str) -> subprocess.CompletedProcess:
    """One script in its own directory under scratch."""
    env = os.environ | SINGLE | {"PLUREL_QUICK": "1"}
    command = [sys.executable, "-I", str(script), *flags]
    where = tempfile.mkdtemp(dir=scratch)
    return subprocess.run(command, cwd=where, capture_output=True, text=True, env=env)


chosen = sys.argv[1] if len(sys.argv) > 1 else "recipes"
if chosen not in (*SETS, "all"):
    sys.exit(f"choose one of {', '.join(SETS)} or all, not {chosen}")
runs = [r for name in (SETS if chosen == "all" else [chosen]) for r in scripts(name)]
cpus = len(os.sched_getaffinity(0)) if hasattr(os, "sched_getaffinity") else os.cpu_count() or 1
with tempfile.TemporaryDirectory() as scratch, ThreadPoolExecutor(cpus) as pool:
    done = list(pool.map(lambda r: run(scratch, *r), runs))
for (script, *flags), result in zip(runs, done):
    label = " ".join([script.name, *flags])
    if result.returncode:
        sys.stdout.write(result.stdout)
        sys.stderr.write(f"{label} failed:\n{result.stderr}\n")
    else:
        print(result.stdout.strip().splitlines()[-1])
failed = sum(result.returncode != 0 for result in done)
if failed:
    sys.exit(f"{failed} of {len(runs)} scripts failed")
print(f"{len(runs)} {chosen} scripts ran with {sys.executable}")
