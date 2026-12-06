#!/usr/bin/env python3
"""Run the hardening model runs as a GPU work queue (one process per GPU).

Every run is resumable: a finished run has metadata.json and is skipped; an
interrupted training run resumes from its train_state.pt. Logs go to
redteam/hardening/logs/<tag>.log.

    python redteam/hardening/train_queue.py core       # reference seeds, ablation, brute force, variants
    python redteam/hardening/train_queue.py extra      # optional extra variant seed
"""

from __future__ import annotations

import os
import queue
import subprocess
import sys
import threading
import time
from pathlib import Path

WS = Path(__file__).resolve().parents[2]
ROOT = WS / os.environ.get("HARDEN_ROOT", "tmp/hardening")
MODELS = ROOT / "models"
LOGS = WS / "redteam" / "hardening" / "logs"
TRAIN = [sys.executable, str(WS / "method" / "train_mini_waft.py")]
WIDE = ["--enc-dims", "48", "64", "96", "128", "--feat-dim", "96", "--iter-dim", "96", "--vit-dim", "192"]

# longest first, so the two GPUs finish at about the same time
CORE = [
    ("better_wide", TRAIN + ["--seed", "0"] + WIDE),
    ("ref_seed0", TRAIN + ["--seed", "0"]),
    ("ref_seed1", TRAIN + ["--seed", "1"]),
    ("ref_seed2", TRAIN + ["--seed", "2"]),
    ("weaker_no_warp", TRAIN + ["--seed", "0", "--no-warp"]),
    ("weaker_quarter_budget", TRAIN + ["--seed", "0", "--steps", "5000"]),
    ("bruteforce_cost_volume", [sys.executable, str(WS / "baseline" / "cost_volume_search.py")]),
]
EXTRA = [
    ("better_wide_seed1", TRAIN + ["--seed", "1"] + WIDE),
]


def gpu_count() -> int:
    import torch

    return max(1, torch.cuda.device_count())


def run(tag: str, cmd: list[str], gpu: int) -> int:
    out = MODELS / tag
    if (out / "metadata.json").exists():
        print(f"[queue] {tag}: already done", flush=True)
        return 0
    out.mkdir(parents=True, exist_ok=True)
    full = cmd + ["--output-dir", str(out), "--device", f"cuda:{gpu}"]
    if cmd[1].endswith("train_mini_waft.py"):
        full += ["--method-name", tag]
    LOGS.mkdir(parents=True, exist_ok=True)
    t0 = time.time()
    print(f"[queue] {tag}: start on cuda:{gpu}", flush=True)
    with open(LOGS / f"{tag}.log", "a") as log:
        log.write(f"$ {' '.join(full)}\n")
        log.flush()
        rc = subprocess.call(full, stdout=log, stderr=subprocess.STDOUT, cwd=WS)
    print(f"[queue] {tag}: rc={rc} after {time.time() - t0:.0f}s", flush=True)
    return rc


def main() -> int:
    which = sys.argv[1] if len(sys.argv) > 1 else "core"
    jobs = {"core": CORE, "extra": EXTRA}[which]
    work: queue.Queue = queue.Queue()
    for job in jobs:
        work.put(job)
    failures: list[str] = []

    def worker(gpu: int) -> None:
        while True:
            try:
                tag, cmd = work.get_nowait()
            except queue.Empty:
                return
            if run(tag, cmd, gpu) != 0:
                failures.append(tag)

    threads = [threading.Thread(target=worker, args=(g,)) for g in range(gpu_count())]
    for t in threads:
        t.start()
    for t in threads:
        t.join()
    if failures:
        print(f"[queue] failed: {failures}", flush=True)
    return 1 if failures else 0


if __name__ == "__main__":
    sys.exit(main())
