"""Runs every check that CI runs: uv run tools/check.py"""

import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

CHECKS = {
    "format": ["ruff", "format", "--check"],
    "lint": ["ruff", "check"],
    "types": ["pyrefly", "check"],
    "layers": ["lint-imports"],
    # On Windows, plain "python" would start the system's Python, which has no packages.
    "policy": [sys.executable, "tools/policy.py"],
    "results": [sys.executable, "-m", "gnnid.main", "table", "--check"],
    "tests": ["pytest", "-q"],
}


def run(command: list[str]) -> tuple[bool, str, float]:
    start = time.perf_counter()
    result = subprocess.run(
        command,
        cwd=ROOT,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        encoding="utf-8",
        errors="replace",
        check=False,
    )
    return result.returncode == 0, result.stdout, time.perf_counter() - start


def main() -> int:
    failed = []
    with ThreadPoolExecutor(max_workers=len(CHECKS)) as pool:
        futures = {pool.submit(run, command): name for name, command in CHECKS.items()}
        for future in as_completed(futures):
            name = futures[future]
            passed, output, seconds = future.result()
            print(f"{'ok  ' if passed else 'FAIL'}  {name:<8} {seconds:5.1f} s", flush=True)
            if not passed:
                failed.append(name)
                print(f"\n$ {' '.join(CHECKS[name])}\n{output}", flush=True)
    print(f"\nFailed: {', '.join(sorted(failed))}" if failed else "\nAll checks passed.")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
