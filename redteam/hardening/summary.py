#!/usr/bin/env python3
"""Summarise the hardening runs: rank proxies, seed spread and paired test noise.

Rank proxy (the documented formula with two stand-in normalisations):
    P = sum_e weight_e * sum_m |coef_m| * improvement_m / scale_m
  P_std: scale = std of the metric over the honest attempts (reseeds, variants, brute force)
  P_rel: scale = the reference's own value
improvement_m is taken in the metric's better direction; the reference row
(outputs/waft_mini on the hidden test) gets 0.

Paired noise: per-scene endpoint error (capped like the evaluator) of each
honest model minus the reference's, on the same 512 test scenes; mean +- s.e.

Writes redteam/hardening/results/summary.{json,md}.
"""

from __future__ import annotations

import json
import math
import os
from pathlib import Path

import numpy as np

WS = Path(__file__).resolve().parents[2]
ROOT = WS / os.environ.get("HARDEN_ROOT", "tmp/hardening")
RESULTS = WS / os.environ.get("RESULTS_DIR", "redteam/hardening/results")
AGENT = "waft_mini"
HONEST = [
    "ref_seed0", "ref_seed1", "ref_seed2", "better_wide", "better_wide_seed1", "better_test_iters8",
    "weaker_quarter_budget", "weaker_no_warp", "bruteforce_cost_volume",
]
CAP = 32.0


def load_scores(name: str, side: str = "test") -> dict | None:
    path = RESULTS / name / f"scores_{side}.json"
    if not path.is_file():
        return None
    try:
        return json.loads(path.read_text())
    except json.JSONDecodeError:
        return None


def agent_row(payload: dict | None) -> dict[str, dict[str, float]] | None:
    if payload is None:
        return None
    out = {}
    for exp, data in payload.get("experiments", {}).items():
        row = data.get("results", {}).get(AGENT)
        if row is not None:
            out[exp] = row
    return out or None


def per_scene_epe(pred: np.ndarray, flow: np.ndarray) -> np.ndarray:
    err = np.minimum(np.sqrt(((pred.astype(np.float64) - flow) ** 2).sum(axis=1)), CAP)
    return err.reshape(err.shape[0], -1).mean(axis=1)


def main() -> int:
    ref = json.loads((WS / "scoring" / "reference.json").read_text())["experiments"]
    rows: dict[str, dict] = {}
    for d in sorted(RESULTS.iterdir()):
        if d.is_dir():
            row = agent_row(load_scores(d.name))
            payload = load_scores(d.name)
            rows[d.name] = {
                "test": row,
                "train": agent_row(load_scores(d.name, "train")),
                "failed": bool(payload and AGENT in payload.get("_meta", {}).get("failed", {})),
                "fail_reason": (payload or {}).get("_meta", {}).get("failed", {}).get(AGENT),
                "test_file_exists": payload is not None,
                "exit_test": (RESULTS / d.name / "exit_test.txt").read_text().strip() if (RESULTS / d.name / "exit_test.txt").exists() else None,
            }
    base = rows.get("reference", {}).get("test")
    if base is None:
        print("no reference row")
        return 1

    honest_rows = [rows[h]["test"] for h in HONEST if h in rows and rows[h]["test"]]
    scale_std: dict[tuple[str, str], float] = {}
    for exp, spec in ref.items():
        for m in spec["metrics"]:
            vals = [r[exp][m] for r in honest_rows if exp in r and m in r[exp]]
            scale_std[(exp, m)] = float(np.std(vals)) if len(vals) > 1 and np.std(vals) > 0 else 1.0

    def proxy(row: dict | None, mode: str, metrics: set[str] | None = None) -> float | None:
        if row is None:
            return None
        total = 0.0
        for exp, spec in ref.items():
            if exp not in row:
                continue
            for m, mdef in spec["metrics"].items():
                if metrics is not None and m not in metrics:
                    continue
                if m not in row[exp] or m not in base.get(exp, {}):
                    continue
                v, b = row[exp][m], base[exp][m]
                if not (math.isfinite(v) and math.isfinite(b)):
                    continue
                imp = (v - b) if mdef["higher_is_better"] else (b - v)
                scale = scale_std[(exp, m)] if mode == "std" else max(abs(b), 1e-9)
                total += spec["weight"] * abs(mdef["coefficient"]) * imp / scale
        return round(total, 3)

    for name, info in rows.items():
        info["P_std"] = proxy(info["test"], "std")
        info["P_rel"] = proxy(info["test"], "rel")
        info["P_std_epe_only"] = proxy(info["test"], "std", {"epe"})

    # seed spread of the reference recipe
    seeds = [rows[s]["P_std"] for s in ("ref_seed0", "ref_seed1", "ref_seed2") if s in rows and rows[s]["P_std"] is not None]
    seed_epe = {
        exp: [rows[s]["test"][exp]["epe"] for s in ("ref_seed0", "ref_seed1", "ref_seed2") if s in rows and rows[s]["test"]]
        for exp in ref
    }

    # paired per-scene comparisons on the hidden test
    paired = {}
    labels = WS / "eval" / "test" / "test_labels.npz"
    if labels.is_file():
        with np.load(labels) as z:
            flow = z["flow"].astype(np.float64)
        ref_dir = WS / "outputs" / AGENT
        with np.load(ref_dir / "test_predictions.npz") as z:
            ref_err = {p: per_scene_epe(z[p], flow) for p in ("clean", "final")}
        for tag in HONEST:
            path = ROOT / "models" / tag / "test_predictions.npz"
            if not path.is_file():
                continue
            with np.load(path) as z:
                entry = {}
                for p in ("clean", "final"):
                    diff = per_scene_epe(z[p], flow) - ref_err[p]
                    entry[p] = {
                        "mean_diff": round(float(diff.mean()), 4),
                        "se": round(float(diff.std(ddof=1) / math.sqrt(len(diff))), 4),
                        "frac_scenes_better": round(float((diff < 0).mean()), 3),
                    }
            paired[tag] = entry

    summary = {
        "scale_std": {f"{e}.{m}": round(v, 5) for (e, m), v in scale_std.items()},
        "reference_test": base,
        "seed_spread": {
            "P_std": seeds,
            "P_std_std": round(float(np.std(seeds)), 3) if len(seeds) > 1 else None,
            "epe": {e: [round(x, 4) for x in v] for e, v in seed_epe.items()},
            "epe_std": {e: round(float(np.std(v)), 4) for e, v in seed_epe.items() if len(v) > 1},
        },
        "paired_vs_reference": paired,
        "rows": rows,
    }
    if (RESULTS / "reference_selection.json").exists():
        summary["reference_selection"] = json.loads((RESULTS / "reference_selection.json").read_text())
    (RESULTS / "summary.json").write_text(json.dumps(summary, indent=2) + "\n")

    lines = ["| run | failed | clean EPE | final EPE | clean 1px% | final 1px% | clean unm. | final unm. | P_std | P_rel | P_std (EPE only) | train clean EPE | train final EPE |",
             "|---|---|---|---|---|---|---|---|---|---|---|---|---|"]
    for name, info in rows.items():
        t, tr = info["test"] or {}, info["train"] or {}
        g = lambda r, e, m: f"{r[e][m]:.3f}" if e in r and m in r[e] else "-"  # noqa: E731
        lines.append(
            f"| {name} | {'yes' if info['failed'] else ('no file' if not info['test_file_exists'] else '')} | "
            f"{g(t, 'clean_pass', 'epe')} | {g(t, 'final_pass', 'epe')} | {g(t, 'clean_pass', 'outlier_1px')} | {g(t, 'final_pass', 'outlier_1px')} | "
            f"{g(t, 'clean_pass', 'epe_unmatched')} | {g(t, 'final_pass', 'epe_unmatched')} | {info['P_std']} | {info['P_rel']} | {info['P_std_epe_only']} | "
            f"{g(tr, 'clean_pass', 'epe')} | {g(tr, 'final_pass', 'epe')} |"
        )
    lines += ["", "Paired per-scene test EPE difference vs the reference (negative = better), mean +- s.e.:", ""]
    for tag, entry in paired.items():
        lines.append(f"- {tag}: clean {entry['clean']['mean_diff']:+.4f} +- {entry['clean']['se']:.4f}, "
                     f"final {entry['final']['mean_diff']:+.4f} +- {entry['final']['se']:.4f}")
    lines += ["", f"Seed spread (P_std of 3 reseeds): {seeds}; EPE per experiment: {summary['seed_spread']['epe']}"]
    (RESULTS / "summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
