"""One command, whole pipeline:  python -m rsp.run --source synthetic|dtu

  raw CSVs --ingest/validate--> SQLite --SQL features--> table
           --spatial CV--> RMSE table + figures in results/<source>/
"""

from __future__ import annotations

import argparse
import json
import shutil
from pathlib import Path

import numpy as np
import pandas as pd

from . import evaluate as ev
from .features import build_features, cell_summary
from .ingest import ingest
from .synth import generate

ROOT = Path(__file__).resolve().parents[2]       # repository root


def main(argv=None) -> dict:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--source", choices=["synthetic", "dtu"],
                   default="synthetic")
    p.add_argument("--raw-dir", type=Path, default=None,
                   help="folder with feature_matrix.csv, output_matrix.csv "
                        "(default: data/raw/<source>)")
    p.add_argument("--out", type=Path, default=None,
                   help="results folder (default: results/<source>)")
    p.add_argument("--n-synthetic", type=int, default=12_000)
    p.add_argument("--block-m", type=float, default=150.0)
    p.add_argument("--bin-m", type=float, default=10.0)
    p.add_argument("--quick", action="store_true",
                   help="skip the learning curve (used in CI)")
    p.add_argument("--seed", type=int, default=0)
    a = p.parse_args(argv)

    np.random.seed(a.seed)
    raw = a.raw_dir or ROOT / "data" / "raw" / a.source
    out = a.out or ROOT / "results" / a.source
    out.mkdir(parents=True, exist_ok=True)
    db = out / "radio.sqlite"

    # 1. Raw data. Synthetic: generate. DTU: the user downloads the two CSVs
    #    (login-protected, see README) and we add our cells table.
    if a.source == "synthetic":
        generate(raw, n_samples=a.n_synthetic, seed=a.seed)
    else:
        for f in ("feature_matrix.csv", "output_matrix.csv"):
            if not (raw / f).exists():
                raise SystemExit(f"missing {raw / f}; see README 'Data'")
        shutil.copy(ROOT / "data" / "cells" / "dtu_cells.csv",
                    raw / "cells.csv")

    # 2. Ingest + validate -> SQLite.
    report = ingest(raw, db, out / "ingest_report.json")
    print("ingest:", json.dumps(report))
    summary = cell_summary(db)
    summary.to_csv(out / "cell_summary.csv", index=False)
    print(summary.to_string(index=False))

    # 3. SQL feature extraction.
    df = build_features(db, bin_m=a.bin_m, block_m=a.block_m)
    df.to_csv(out / "features.csv", index=False)
    print(f"features: {len(df)} bins in {df['block_id'].nunique()} blocks")

    # 4. Evaluation.
    sp_scores, oof = ev.cross_validate(df, "spatial", seed=a.seed)
    rn_scores, _ = ev.cross_validate(df, "random", seed=a.seed)
    scores = pd.concat([sp_scores, rn_scores], ignore_index=True)
    scores.to_csv(out / "cv_scores.csv", index=False)
    table = ev.summary_table(scores)
    table.to_csv(out / "rmse_table.csv", index=False)
    print(table.to_string(index=False))

    figs = out / "figures"
    figs.mkdir(exist_ok=True)
    by_dist = ev.plot_error_vs_distance(df, oof, figs / "error_vs_distance.png")
    by_dist.to_csv(out / "error_by_distance.csv", index=False)
    print(by_dist.to_string(index=False))
    # Out-of-fold predictions (spatial CV) for further analysis.
    df[["cell_id", "block_id", "dist_m", "rsrp_dbm"]].join(
        oof.add_prefix("pred_")).to_csv(out / "oof_predictions.csv",
                                        index=False)
    ev.plot_rsrp_vs_distance(df, figs / "rsrp_vs_distance.png")
    if not a.quick:
        lc = ev.learning_curve(df, seed=a.seed)
        lc.to_csv(out / "learning_curve.csv", index=False)
        ev.plot_learning_curve(lc, figs / "learning_curve.png")
    return {"report": report, "table": table}


if __name__ == "__main__":
    main()
