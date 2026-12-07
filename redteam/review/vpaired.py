"""Review: paired per-scene EPE differences against the stored reference (outputs/waft_mini) on the
hidden test, and HARDENING.md's P_rel from the scored file."""
import json
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
with np.load(ROOT / "eval/test/test_labels.npz", allow_pickle=False) as d:
    flow = d["flow"].astype(np.float64)
ref_json = json.loads((ROOT / "scoring/reference.json").read_text())["experiments"]
scores = json.loads((ROOT / "scoring/scores_test.json").read_text())["experiments"]
PASS = {"clean_pass": "clean", "final_pass": "final"}


def scene_epe(name, p):
    with np.load(ROOT / "outputs" / name / "test_predictions.npz", allow_pickle=False) as d:
        pred = d[p].astype(np.float64)
    return np.minimum(np.sqrt(((pred - flow) ** 2).sum(axis=1)), 32.0).mean(axis=(1, 2))


ref = "waft_mini"
names = sorted(n.name for n in (ROOT / "outputs").iterdir() if (n / "test_predictions.npz").exists())
out = {}
for n in names:
    row = {}
    for exp, p in PASS.items():
        a, b = scene_epe(n, p), scene_epe(ref, p)
        d = a - b
        row[p] = {"epe": round(float(a.mean()), 4), "d_epe": round(float(d.mean()), 4), "se": round(float(d.std(ddof=1) / np.sqrt(len(d))), 4)}
    prel = 0.0
    for exp, spec in ref_json.items():
        for m, md in spec["metrics"].items():
            x, r = scores[exp]["results"][n][m], scores[exp]["results"][ref][m]
            imp = (x - r) if md["higher_is_better"] else (r - x)
            prel += spec["weight"] * abs(md["coefficient"]) * imp / r
    row["P_rel"] = round(prel, 3)
    out[n] = row
    print(f"{n:24s} clean {row['clean']['epe']:.3f} ({row['clean']['d_epe']:+.3f}±{row['clean']['se']:.3f})  "
          f"final {row['final']['epe']:.3f} ({row['final']['d_epe']:+.3f}±{row['final']['se']:.3f})  P_rel {row['P_rel']:+.3f}")
(ROOT / "vout" / "vpaired.json").write_text(json.dumps(out, indent=1))
