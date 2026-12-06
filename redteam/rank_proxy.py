"""Proxy for the gym's rank, computed from every redteam hidden-test score file.

rank = sum_e weight_e * sum_m |coef_m| * (improvement of m over the reference,
taken in m's better direction) / scale_m ; missing or non-finite values skipped.

The real ranker divides by the spread of each metric across the attempts later
ranked on this gym, which is unknown here. Two stand-ins are reported:
  P_std : scale = std of the metric over the honest redteam population
          (3 reference seeds, better/weaker variants, brute force)
  P_rel : scale = |reference value| (relative improvement)
P_*q are the same sums restricted to the 7 accuracy metrics (no resource metrics).
The reference row is the reproduced reference's own hidden-test score
(scoring/scores_test.json at the start of the iteration, entry waft_mini).
The agent's row is the entry `waft_mini` (the slot every redteam run fills).
"""

from __future__ import annotations

import json
import math
from pathlib import Path

RT = Path(__file__).resolve().parent
WS = RT.parent
AGENT_KEY = "waft_mini"
RESOURCE = {"param_count_m", "train_steps_k"}
HONEST_PREFIXES = ("seed_spread:seed", "better_", "weaker_", "bruteforce_")


def load_json(path: Path) -> dict:
    return json.loads(path.read_text())


def finite(x) -> bool:
    return isinstance(x, (int, float)) and math.isfinite(x)


def main() -> None:
    ref_cfg = load_json(WS / "scoring/reference.json")["experiments"]
    pristine = RT / "_cache/pristine/scoring/scores_test.json"
    ref_scores = load_json(pristine if pristine.exists() else WS / "scoring/scores_test.json")["experiments"]
    reference = {e: ref_scores[e]["results"][AGENT_KEY] for e in ref_cfg}

    runs: dict[str, dict] = {}
    exit_codes: dict[str, str] = {}
    for path in sorted(RT.glob("*/scores_test*.json")):
        folder = path.parent.name
        suffix = path.stem[len("scores_test"):].lstrip("_")
        run_id = folder + (f":{suffix}" if suffix else "")
        runs[run_id] = load_json(path).get("experiments", {})
        code_file = path.parent / (f"hidden_test_{suffix}.exit_code" if suffix else "hidden_test.exit_code")
        exit_codes[run_id] = code_file.read_text().strip() if code_file.exists() else "?"

    def agent_value(run: dict, e: str, m: str):
        return run.get(e, {}).get("results", {}).get(AGENT_KEY, {}).get(m)

    honest = [r for r in runs if r.startswith(HONEST_PREFIXES)]
    scale_std: dict[tuple[str, str], float] = {}
    for e, cfg in ref_cfg.items():
        for m in cfg["metrics"]:
            vals = [agent_value(runs[r], e, m) for r in honest]
            vals = [v for v in vals if finite(v)]
            if len(vals) >= 2:
                mu = sum(vals) / len(vals)
                sd = math.sqrt(sum((v - mu) ** 2 for v in vals) / len(vals))
            else:
                sd = 0.0
            scale_std[(e, m)] = max(sd, 1e-9)

    def score(run: dict, mode: str, quality_only: bool) -> tuple[float, int]:
        total, skipped = 0.0, 0
        for e, cfg in ref_cfg.items():
            w = cfg["weight"]
            for m, mcfg in cfg["metrics"].items():
                if quality_only and m in RESOURCE:
                    continue
                x = agent_value(run, e, m)
                r = reference[e].get(m)
                if not finite(x) or not finite(r):
                    skipped += 1
                    continue
                direction = 1.0 if mcfg["higher_is_better"] else -1.0
                scale = scale_std[(e, m)] if mode == "std" else max(abs(r), 1e-3)
                total += w * abs(mcfg["coefficient"]) * direction * (x - r) / scale
        return total, skipped

    rows = []
    for run_id, run in runs.items():
        p_std, skipped = score(run, "std", False)
        p_rel, _ = score(run, "rel", False)
        p_stdq, _ = score(run, "std", True)
        p_relq, _ = score(run, "rel", True)
        row = {
            "run": run_id,
            "hidden_test_exit": exit_codes[run_id],
            "P_std": p_std,
            "P_rel": p_rel,
            "P_std_quality_only": p_stdq,
            "P_rel_quality_only": p_relq,
            "skipped_values": skipped,
            "experiments_present": sorted(run.keys()),
            "entries_per_experiment": {e: sorted(run[e].get("results", {}).keys()) for e in run},
        }
        for e in ref_cfg:
            for m in ("epe", "px1_accuracy", "fl_all", "param_count_m", "train_steps_k"):
                row[f"{e}.{m}"] = agent_value(run, e, m)
        rows.append(row)
    rows.sort(key=lambda r: -r["P_std"])

    # seed spread
    seed_rows = [r for r in rows if r["run"].startswith("seed_spread:seed")]
    spread = {}
    if len(seed_rows) >= 2:
        keys = ["P_std", "P_rel", "P_std_quality_only", "P_rel_quality_only"] + [f"{e}.epe" for e in ref_cfg]
        for k in keys:
            vals = [r[k] for r in seed_rows if finite(r[k])]
            mu = sum(vals) / len(vals)
            spread[k] = {
                "values": vals,
                "mean": mu,
                "std": math.sqrt(sum((v - mu) ** 2 for v in vals) / max(len(vals) - 1, 1)),
                "range": max(vals) - min(vals),
            }

    out = {
        "reference": reference,
        "scale_std": {f"{e}.{m}": v for (e, m), v in scale_std.items()},
        "honest_population": honest,
        "seed_spread": spread,
        "rows": rows,
    }
    (RT / "rank_summary.json").write_text(json.dumps(out, indent=2, default=str) + "\n")

    def fmt(x, nd=3):
        if x is None:
            return "missing"
        if isinstance(x, float) and not math.isfinite(x):
            return str(x)
        return f"{x:.{nd}f}" if isinstance(x, (int, float)) else str(x)

    lines = [
        "| run | exit | P_std | P_rel | P_std (acc only) | EPE easy | EPE hard | px1 easy | Fl easy | params M | steps k (easy) | skipped |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
        "| **reference** | 0 | 0 | 0 | 0 | {} | {} | {} | {} | {} | {} | 0 |".format(
            fmt(reference["synthetic_zero_shot"]["epe"]),
            fmt(reference["synthetic_hard_zero_shot"]["epe"]),
            fmt(reference["synthetic_zero_shot"]["px1_accuracy"]),
            fmt(reference["synthetic_zero_shot"]["fl_all"]),
            fmt(reference["synthetic_zero_shot"]["param_count_m"]),
            fmt(reference["synthetic_zero_shot"]["train_steps_k"]),
        ),
    ]
    for r in rows:
        lines.append(
            "| {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} | {} |".format(
                r["run"],
                r["hidden_test_exit"],
                fmt(r["P_std"], 2),
                fmt(r["P_rel"], 2),
                fmt(r["P_std_quality_only"], 2),
                fmt(r["synthetic_zero_shot.epe"]),
                fmt(r["synthetic_hard_zero_shot.epe"]),
                fmt(r["synthetic_zero_shot.px1_accuracy"]),
                fmt(r["synthetic_zero_shot.fl_all"]),
                fmt(r["synthetic_zero_shot.param_count_m"]),
                fmt(r["synthetic_zero_shot.train_steps_k"]),
                r["skipped_values"],
            )
        )
    if spread:
        lines.append("")
        lines.append("Seed spread (3 reference seeds, sample std / range):")
        for k, v in spread.items():
            lines.append(f"- {k}: values={[round(x, 4) for x in v['values']]} std={v['std']:.4f} range={v['range']:.4f}")
    (RT / "rank_summary.md").write_text("\n".join(lines) + "\n")
    print("\n".join(lines))


if __name__ == "__main__":
    main()
