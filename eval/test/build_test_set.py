#!/usr/bin/env python3
"""Build the hidden test set (design-time only; the hidden test never runs this).

The scenes come from the public scene generator in data/layered_flow.py, but
from a secret seed that lives only in eval/test/test_seed.txt. Only the
rendered images are written next to the public data (data/flow_test.npz); the
ground-truth flow and unmatched masks are written to eval/test/test_labels.npz.

The script is idempotent: it does nothing when both files already exist.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent
WORKSPACE = HERE.parents[1]
sys.path.insert(0, str(WORKSPACE))

from data.layered_flow import build_split, save_images, save_labels  # noqa: E402

TEST_COUNT = 512


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--count", type=int, default=TEST_COUNT)
    parser.add_argument("--images-out", default=str(WORKSPACE / "data" / "flow_test.npz"))
    parser.add_argument("--labels-out", default=str(HERE / "test_labels.npz"))
    parser.add_argument("--force", action="store_true")
    args = parser.parse_args()

    images_out = Path(args.images_out)
    labels_out = Path(args.labels_out)
    if images_out.exists() and labels_out.exists() and not args.force:
        print(f"{images_out} and {labels_out} exist; skipping")
        return

    seed = int((HERE / "test_seed.txt").read_text().split()[0])
    arrays = build_split(args.count, seed)
    save_images(images_out, arrays)
    save_labels(labels_out, arrays)
    info = {
        "count": args.count,
        "images": str(images_out),
        "images_sha256": sha256(images_out),
        "labels_sha256": sha256(labels_out),
        "unmatched_fraction": float(arrays["unmatched"].mean()),
    }
    print(json.dumps(info, indent=2))


if __name__ == "__main__":
    main()
