"""Compare independent-job OptiX launches against one in-process batch.

Arms, each over the same jobs file (JSON lines with script and out; see bob_gpu.py --jobs):
  cold    one bob_gpu.py process per job, every launch counted
  batch   one process, fresh session per job (isolates Python start and import cost)
  reuse   one process, one session across up to N jobs

Every arm writes to its own folder. Reuse is judged by timing only if every output
file matches the cold arm byte for byte. Pass --device and render flags after --.
Example: python bench_jobs.py jobs.jsonl --reuse 16 --repeats 3 -- --no-denoise --spp 16
"""

import argparse
import hashlib
import json
import subprocess
import sys
import tempfile
import time
from pathlib import Path

HERE = Path(__file__).resolve().parent
ARMS = ("cold", "batch", "reuse")


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def outputs(jobs, folder):
    """Map each job to its files in folder, using the stock frame naming."""
    return [Path(folder) / Path(job["out"]).name for job in jobs]


def run_arm(arm, jobs, folder, flags, reuse):
    folder = Path(folder)
    rows = [{**job, "out": str(folder / Path(job["out"]).name)} for job in jobs]
    base = [sys.executable, str(HERE / "bob_gpu.py"), "render", "--json", *flags]
    start = time.perf_counter()
    reports, procs = [], []
    if arm == "cold":
        for row in rows:
            cmd = [*base, "--out", row["out"], row["script"]]
            procs.append(subprocess.run(cmd, capture_output=True, text=True, check=False))
            reports.append(json.loads(procs[-1].stdout.splitlines()[-1]))
    else:
        manifest = folder / "jobs.jsonl"
        manifest.write_text("".join(json.dumps(r) + "\n" for r in rows), encoding="utf-8")
        cmd = [
            *base,
            "--jobs",
            str(manifest),
            "--reuse-session",
            str(reuse if arm == "reuse" else 0),
        ]
        proc = subprocess.run(cmd, capture_output=True, text=True, check=False)
        procs.append(proc)
        reports = [json.loads(line) for line in proc.stdout.splitlines()]
        reports = [r for r in reports if not r.get("summary")]
    wall = time.perf_counter() - start
    ok = all(r.get("ok") for r in reports) and len(reports) == len(jobs)
    return {"arm": arm, "wall_s": round(wall, 3), "ok": ok, "reports": reports}


def main():
    parser = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawTextHelpFormatter
    )
    parser.add_argument("jobs", type=Path)
    parser.add_argument("--reuse", type=int, default=16)
    parser.add_argument("--repeats", type=int, default=1)
    parser.add_argument("flags", nargs="*", help="after --, flags passed to bob_gpu.py render")
    args = parser.parse_args()
    jobs = [json.loads(x) for x in args.jobs.read_text().splitlines() if x.strip()]
    if any(set(job) != {"script", "out"} for job in jobs):
        parser.error("jobs may only set script and out; pass render flags after --")
    results = []
    with tempfile.TemporaryDirectory() as root:
        for repeat in range(args.repeats):
            # Rotate the arm order so no arm always runs first on a cold disk cache.
            order = ARMS[repeat % 3 :] + ARMS[: repeat % 3]
            hashes = {}
            for arm in order:
                folder = Path(root) / f"{repeat}-{arm}"
                folder.mkdir()
                result = run_arm(arm, jobs, folder, args.flags, args.reuse)
                files = sorted(folder.glob("*.png"))
                hashes[arm] = [(f.name, sha(f)) for f in files]
                result.pop("reports")
                results.append({**result, "repeat": repeat, "files": len(files)})
            identical = hashes["cold"] == hashes["batch"] == hashes["reuse"] and bool(
                hashes["cold"]
            )
            results.append({"repeat": repeat, "outputs_identical": identical})
    print(json.dumps(results, indent=1))
    return 0 if all(r.get("ok", True) and r.get("outputs_identical", True) for r in results) else 1


if __name__ == "__main__":
    sys.exit(main())
