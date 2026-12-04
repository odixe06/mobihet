#!/usr/bin/env python3
"""Compare byte-identical OneDrive range reads over different connection counts."""

import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("remote", help="rclone remote:path to one object, such as onedrive:store/files/md5/ab/...")
    parser.add_argument("--sample-mib", type=int, default=16)
    parser.add_argument("--streams", type=int, nargs="+", default=[1, 4, 8, 16])
    parser.add_argument("--out", type=Path)
    args = parser.parse_args()
    size = args.sample_mib * 2**20
    if size <= 0 or not args.streams or not all(0 < count <= size for count in args.streams):
        parser.error("sample size and connection counts must be positive")

    def read_range(offset, length, use_http1):
        flags = ["--disable-http2"] if use_http1 else []
        try:
            run = subprocess.run(
                ["rclone", "cat", args.remote, "--offset", str(offset), "--count", str(length),
                 "--contimeout", "15s", "--timeout", "45s", "--retries", "1",
                 "--low-level-retries", "2", *flags],
                capture_output=True, check=True, timeout=180,
            )
        except (subprocess.CalledProcessError, subprocess.TimeoutExpired):
            raise RuntimeError(f"Range read failed at byte {offset}") from None
        if len(run.stdout) != length:
            raise ValueError(f"Short range at byte {offset}: {len(run.stdout)} / {length}")
        return run.stdout

    results = []
    for count in args.streams:
        bounds = [size * index // count for index in range(count + 1)]
        start = time.monotonic()
        with ThreadPoolExecutor(max_workers=count) as pool:
            jobs = [pool.submit(read_range, lo, hi - lo, count > 1)
                    for lo, hi in zip(bounds, bounds[1:])]
            sha = hashlib.sha256()
            for job in jobs:
                sha.update(job.result())
        seconds = time.monotonic() - start
        row = dict(connections=count, bytes=size, seconds=seconds,
                   mb_s=size / seconds / 1e6, sha256=sha.hexdigest())
        if results and row["sha256"] != results[0]["sha256"]:
            raise ValueError(f"Bytes differ at {count} connections")
        print(json.dumps(row), flush=True)
        results.append(row)
    if args.out:
        args.out.write_text(json.dumps(results, indent=2) + "\n")


if __name__ == "__main__":
    main()
