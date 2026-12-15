#!/usr/bin/env python3
"""Seed, build, and replay (or fuzz) cargo-fuzz targets in parallel."""

import argparse
import os
import subprocess
import sys
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path
from tempfile import TemporaryDirectory


ROOT = Path(__file__).resolve().parents[1]
# The crates deny unsafe code, so AddressSanitizer costs ~4x throughput for little coverage.
SANITIZER = ("--sanitizer", "none")


def main():
    targets = subprocess.check_output(
        ["cargo", "fuzz", "list"], cwd=ROOT, text=True
    ).splitlines()
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "targets", nargs="*", choices=targets, metavar="TARGET",
        help=f"default: all of {', '.join(targets)}",
    )
    parser.add_argument(
        "--seconds", type=int, default=0,
        help="fuzzing seconds per target; zero replays the corpus",
    )
    parser.add_argument(
        "--jobs", type=int, default=os.cpu_count() or 1,
        help="targets run concurrently",
    )
    parser.add_argument(
        "--seeds-only", action="store_true",
        help="use a temporary corpus initialized from the repository seeds",
    )
    args = parser.parse_args()
    if args.seconds < 0:
        parser.error("--seconds must be nonnegative")
    if args.jobs < 1:
        parser.error("--jobs must be positive")

    selected = args.targets or targets
    if args.seeds_only:
        with TemporaryDirectory(prefix="mpx-fuzz-seeds-") as corpus:
            return run_targets(selected, args.seconds, args.jobs, Path(corpus))
    return run_targets(selected, args.seconds, args.jobs, ROOT / "fuzz" / "corpus")


def run_targets(targets, seconds, jobs, corpus):
    subprocess.run(
        ["cargo", "test", "--quiet", "--locked", "--manifest-path", "fuzz/Cargo.toml",
         "--lib"],
        cwd=ROOT, check=True,
    )
    subprocess.run(
        ["cargo", "run", "--quiet", "--locked", "--manifest-path", "fuzz/Cargo.toml",
         "--example", "seed", "--", str(corpus)],
        cwd=ROOT, check=True,
    )
    build = ["cargo", "fuzz", "build", *SANITIZER]
    if len(targets) == 1:
        build.append(targets[0])
    subprocess.run(build, cwd=ROOT, check=True)
    limit = f"-max_total_time={seconds}" if seconds > 0 else "-runs=0"

    def run(target):
        command = ["cargo", "fuzz", "run", *SANITIZER, target, str(corpus / target),
                   "--", "-timeout=10", limit]
        return subprocess.run(
            command, cwd=ROOT, stdout=subprocess.PIPE, stderr=subprocess.STDOUT, text=True,
        )

    failed = []
    with ThreadPoolExecutor(max_workers=jobs) as pool:
        pending = {pool.submit(run, target): target for target in targets}
        for job in as_completed(pending):
            target = pending[job]
            result = job.result()
            if result.returncode:
                print(result.stdout, flush=True)
                failed.append(target)
                summary = "FAILED"
            else:
                summary = next(
                    (line for line in reversed(result.stdout.splitlines()) if line.startswith("Done ")),
                    "Done",
                )
            print(f"{target}: {summary}", flush=True)
    if failed:
        print(f"Failed targets: {', '.join(failed)}", file=sys.stderr)
    return 1 if failed else 0


if __name__ == "__main__":
    raise SystemExit(main())
