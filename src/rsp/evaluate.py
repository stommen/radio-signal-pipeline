"""Evaluation: leakage-free spatial cross-validation, RMSE, figures.

Why not a random split? Neighbouring bins along a drive route have almost
the same shadowing (it is correlated over tens of metres). With a random
split, the test bin's neighbour is in the training set, so a flexible model
can "look up" the answer and the score is optimistic. Holding out whole
spatial blocks (here 150 m x 150 m) forces the model to predict at places
it has never seen, which is the real use case (predicting coverage where
nobody has driven). See Roberts et al., "Cross-validation strategies for
data with temporal, spatial, hierarchical, or phylogenetic structure",
Ecography 40, 913-929 (2017).

We also run the random split, only to *show* how much it would flatter
the models.
"""

from __future__ import annotations

import time

import matplotlib

matplotlib.use("Agg")                      # no display needed (CI, servers)
import matplotlib.pyplot as plt            # noqa: E402
import numpy as np                         # noqa: E402
import pandas as pd                        # noqa: E402
from sklearn.model_selection import GroupKFold, KFold  # noqa: E402

from .models import make_models            # noqa: E402

MODEL_ORDER = ["physics", "ml", "hybrid"]
COLORS = {"physics": "#4C72B0", "ml": "#DD8452", "hybrid": "#55A868"}


def rmse(y, yhat) -> float:
    return float(np.sqrt(np.mean((np.asarray(y) - np.asarray(yhat)) ** 2)))


def splits(df: pd.DataFrame, kind: str, n_splits: int = 5, seed: int = 0):
    """Yield (train_idx, test_idx) for 'spatial' (by block) or 'random'."""
    if kind == "spatial":
        # GroupKFold: every block lands in exactly one test fold, and no
        # block is ever split between train and test.
        return GroupKFold(n_splits=n_splits).split(df, groups=df["block_id"])
    if kind == "random":
        return KFold(n_splits, shuffle=True, random_state=seed).split(df)
    raise ValueError(kind)


def cross_validate(df: pd.DataFrame, kind: str = "spatial",
                   n_splits: int = 5, seed: int = 0):
    """Return (per-fold scores, out-of-fold predictions)."""
    scores, oof = [], pd.DataFrame(index=df.index)
    for fold, (tr, te) in enumerate(splits(df, kind, n_splits, seed)):
        train, test = df.iloc[tr], df.iloc[te]
        if kind == "spatial":    # guard: no block on both sides
            assert not set(train["block_id"]) & set(test["block_id"])
        for name, model in make_models(seed).items():
            t0 = time.perf_counter()
            pred = model.fit(train).predict(test)
            scores.append({"split": kind, "fold": fold, "model": name,
                           "rmse_db": rmse(test["rsrp_dbm"], pred),
                           "n_train": len(train), "n_test": len(test),
                           "fit_s": time.perf_counter() - t0})
            oof.loc[test.index, name] = pred
    return pd.DataFrame(scores), oof


def learning_curve(df: pd.DataFrame, fractions=(0.05, 0.1, 0.2, 0.4, 0.7, 1.0),
                   n_splits: int = 5, repeats: int = 3, seed: int = 0):
    """RMSE vs amount of training data, using spatial folds.

    For each spatial fold the test blocks stay fixed; we train on a random
    subset of the *training blocks* (whole blocks, so the subset is still
    spatially honest). Repeated with different subsets to average noise.
    """
    rng = np.random.default_rng(seed)
    rows = []
    for fold, (tr, te) in enumerate(splits(df, "spatial", n_splits)):
        train_all, test = df.iloc[tr], df.iloc[te]
        blocks = train_all["block_id"].unique()
        for frac in fractions:
            for rep in range(repeats if frac < 1 else 1):
                k = max(2, int(round(frac * len(blocks))))
                keep = rng.choice(blocks, size=k, replace=False)
                train = train_all[train_all["block_id"].isin(keep)]
                for name, model in make_models(seed).items():
                    pred = model.fit(train).predict(test)
                    rows.append({"fold": fold, "fraction": frac, "rep": rep,
                                 "n_train": len(train), "model": name,
                                 "rmse_db": rmse(test["rsrp_dbm"], pred)})
    return pd.DataFrame(rows)


def summary_table(scores: pd.DataFrame) -> pd.DataFrame:
    """Mean and std of RMSE over folds, one row per (split, model)."""
    t = (scores.groupby(["split", "model"])["rmse_db"]
         .agg(["mean", "std"]).round(2).reset_index())
    t["model"] = pd.Categorical(t["model"], MODEL_ORDER, ordered=True)
    return t.sort_values(["split", "model"]).reset_index(drop=True)


# ----------------------------------------------------------------- figures

def plot_error_vs_distance(df, oof, path, n_bins=8):
    """Main figure: RMSE of each model in distance bins (spatial CV)."""
    edges = np.unique(np.quantile(df["dist_m"], np.linspace(0, 1, n_bins + 1)))
    which = np.clip(np.digitize(df["dist_m"], edges[1:-1]), 0, len(edges) - 2)
    centres = [np.median(df["dist_m"][which == b])
               for b in range(len(edges) - 1)]
    table = pd.DataFrame({"dist_lo_m": edges[:-1], "dist_hi_m": edges[1:],
                          "dist_median_m": centres,
                          "n_bins": np.bincount(which)})
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in MODEL_ORDER:
        err = [rmse(df["rsrp_dbm"][which == b], oof[name][which == b])
               for b in range(len(edges) - 1)]
        table[f"rmse_{name}_db"] = err
        ax.plot(centres, err, "o-", color=COLORS[name], label=name)
    ax.set_xscale("log")
    ax.set_xlabel("distance to serving cell [m] (bin median)")
    ax.set_ylabel("RMSE [dB]")
    ax.set_title("Held-out error vs distance (spatial-block CV)")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
    return table.round(2)


def plot_learning_curve(lc, path):
    """RMSE vs number of training bins, mean ± std over folds/repeats."""
    g = lc.groupby(["model", "fraction"]).agg(
        n=("n_train", "mean"), m=("rmse_db", "mean"), s=("rmse_db", "std"))
    fig, ax = plt.subplots(figsize=(6, 4))
    for name in MODEL_ORDER:
        d = g.loc[name]
        ax.errorbar(d["n"], d["m"], yerr=d["s"], fmt="o-", capsize=3,
                    color=COLORS[name], label=name)
    ax.set_xscale("log")
    ax.set_xlabel("training bins (whole spatial blocks)")
    ax.set_ylabel("held-out RMSE [dB]")
    ax.set_title("Learning curve")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def plot_rsrp_vs_distance(df, path):
    """Data overview: RSRP vs distance per cell, with the full-data fit."""
    from .physics import fit_log_distance, log_distance_rsrp
    fig, ax = plt.subplots(figsize=(6, 4))
    for cid, g in df.groupby("cell_id"):
        a, n = fit_log_distance(g["dist_m"], g["rsrp_dbm"])
        f = g["freq_mhz"].iloc[0]
        pts = ax.scatter(g["dist_m"], g["rsrp_dbm"], s=3, alpha=0.3)
        d = np.geomspace(g["dist_m"].min(), g["dist_m"].max(), 50)
        ax.plot(d, log_distance_rsrp(d, a, n), color=pts.get_facecolor()[0],
                alpha=1, lw=2, label=f"cell {cid} ({f:.0f} MHz): n = {n:.2f}")
    ax.set_xscale("log")
    ax.set_xlabel("distance [m]")
    ax.set_ylabel("RSRP [dBm] (bin average)")
    ax.set_title("Data and log-distance fit per cell")
    ax.grid(alpha=0.3, which="both")
    ax.legend(frameon=False, fontsize=8)
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)
