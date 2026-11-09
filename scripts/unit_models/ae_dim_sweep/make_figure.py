"""Step 3: variance explained vs code size (one line per modality), the tables, the numbers.

Lines are medians over seeds (early stopping makes single runs fail occasionally); dots are the
single seeds; dashed lines are PCA with the same number of components (linear reference).

Reads sweep_table.csv (evaluate_runs.py) and pca_reference.csv (evaluate_release.py); writes
ae_dim_sweep.{pdf,png,svg} (with the PCA reference), ae_dim_sweep_no_pca.{pdf,png,svg},
sweep_summary.csv (median, mean, SD, min, max over seeds), ae_dim_sweep_table.csv (compact, for
the SI) and summary_numbers.json.
"""

from __future__ import annotations

import json

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from common import LABELS, MODALITIES, OUT_DIR

# ---- settings -----------------------------------------------------------------------------------
SIZES = (5, 10, 20, 40)
RELEASED_SIZE = 20
# First three slots of the reference categorical palette (validated all-pairs for CVD).
COLORS = {"waveform": "#2a78d6", "acg": "#eb6834", "stpc": "#1baf7a"}
SHORT = {"waveform": "Waveform", "acg": "3D ACG", "stpc": "Coupling"}
# Panels: (column, y label). "fve_typical" excludes the TEST units outside the TRAIN coupling
# range (see common.TYPICAL_COUPLING_PERCENTILE); the CSV also holds the all-unit FVE.
PANELS = (
    ("fve_typical", "Variance explained\n(held-out units)"),
    ("median_unit_r2", "Median per-unit $R^2$\n(held-out units)"),
)
FIGSIZE = (4.6, 1.85)
FONT_SIZE = 6.5
# -------------------------------------------------------------------------------------------------


def seed_summary(table: pd.DataFrame) -> pd.DataFrame:
    runs = table[table["model"] != "release"]
    metrics = ["fve", "fve_typical", "median_unit_r2", "mse", "mse_typical", "epochs_run", "best_epoch"]
    agg = runs.groupby(["modality", "code_size"])[metrics].agg(["median", "mean", "std", "min", "max"])
    agg.columns = [f"{a}_{b}" for a, b in agg.columns]
    agg["n_seeds"] = runs.groupby(["modality", "code_size"]).size()
    return agg.reset_index()


def compact_table(summary, table, pca) -> pd.DataFrame:
    """One row per modality and code size: the numbers quoted in the SI."""
    release = table[table["model"] == "release"].set_index("modality")
    rows = []
    for m in MODALITIES:
        for d in SIZES:
            s = summary[(summary["modality"] == m) & (summary["code_size"] == d)].iloc[0]
            p = pca[(pca["modality"] == m) & (pca["code_size"] == d)].iloc[0]
            rows.append(
                {
                    "modality": LABELS[m],
                    "code_size": d,
                    "n_seeds": int(s["n_seeds"]),
                    "fve_median": round(s["fve_typical_median"], 4),
                    "fve_min": round(s["fve_typical_min"], 4),
                    "fve_max": round(s["fve_typical_max"], 4),
                    "fve_all_units_median": round(s["fve_median"], 4),
                    "median_unit_r2_median": round(s["median_unit_r2_median"], 4),
                    "median_unit_r2_min": round(s["median_unit_r2_min"], 4),
                    "median_unit_r2_max": round(s["median_unit_r2_max"], 4),
                    "best_epoch_median": int(s["best_epoch_median"]),
                    "pca_fve": round(p["fve_typical"], 4),
                    "pca_median_unit_r2": round(p["median_unit_r2"], 4),
                    "released_model_fve": round(release.loc[m, "fve_typical"], 4) if d == RELEASED_SIZE else np.nan,
                    "released_model_median_unit_r2": round(release.loc[m, "median_unit_r2"], 4) if d == RELEASED_SIZE else np.nan,
                }
            )
    return pd.DataFrame(rows)


def plot(summary, runs, pca, show_pca: bool, stem: str):
    plt.rcParams.update(
        {
            "font.size": FONT_SIZE,
            "axes.linewidth": 0.5,
            "xtick.major.width": 0.5,
            "ytick.major.width": 0.5,
            "xtick.major.size": 2,
            "ytick.major.size": 2,
            "pdf.fonttype": 42,
            "svg.fonttype": "none",
        }
    )
    fig, axes = plt.subplots(1, len(PANELS), figsize=FIGSIZE, constrained_layout=True)
    for (column, ylabel), ax, letter in zip(PANELS, axes, "ab"):
        for m in MODALITIES:
            s = summary[summary["modality"] == m].sort_values("code_size")
            r = runs[runs["modality"] == m]
            jitter = np.exp(np.random.default_rng(0).uniform(-0.04, 0.04, len(r)))
            ax.scatter(r["code_size"] * jitter, r[column], s=4, color=COLORS[m], alpha=0.5, linewidths=0, zorder=2)
            ax.plot(
                s["code_size"], s[f"{column}_median"], color=COLORS[m], lw=1.2, marker="o", ms=2.5, zorder=3
            )
            if show_pca:
                p = pca[pca["modality"] == m].sort_values("code_size")
                ax.plot(
                    p["code_size"], p[column], color=COLORS[m], lw=0.8, ls=(0, (2.5, 1.5)), alpha=0.8, zorder=1
                )
        ax.axvline(RELEASED_SIZE, color="0.6", lw=0.5, ls=":", zorder=0)
        ax.set_xscale("log", base=2)
        ax.set_xticks(SIZES)
        ax.set_xticklabels([str(s) for s in SIZES])
        ax.minorticks_off()
        ax.set_xlim(SIZES[0] / 1.25, SIZES[-1] * 1.25)
        ax.set_xlabel("Code size per modality")
        ax.set_ylabel(ylabel)
        ax.spines[["top", "right"]].set_visible(False)
        ax.grid(axis="y", color="0.9", lw=0.4, zorder=0)
        ax.text(-0.3, 1.02, letter, transform=ax.transAxes, fontweight="bold", va="bottom")

    # Direct labels at the right end of panel a name the modalities; the legend explains styles.
    ax = axes[0]
    column = PANELS[0][0]
    ends = {
        m: summary[(summary["modality"] == m) & (summary["code_size"] == SIZES[-1])][f"{column}_median"].item()
        for m in MODALITIES
    }
    lo, hi = ax.get_ylim()
    placed = []
    for m in sorted(MODALITIES, key=lambda m: ends[m]):
        y = ends[m] if not placed else max(ends[m], placed[-1] + 0.07 * (hi - lo))
        placed.append(y)
        ax.annotate(
            SHORT[m],
            (SIZES[-1], ends[m]),
            xytext=(SIZES[-1] * 1.08, y),
            textcoords="data",
            va="center",
            fontsize=FONT_SIZE - 0.5,
            color="0.15",
            annotation_clip=False,
        )
    n_seeds = int(summary["n_seeds"].min())
    handles = [
        plt.Line2D([], [], color="0.3", lw=1.2, marker="o", ms=2.5, label=f"AE, median of {n_seeds} seeds"),
        plt.Line2D([], [], color="0.3", lw=0, marker="o", ms=1.8, alpha=0.6, label="AE, single seeds"),
    ]
    if show_pca:
        handles.append(plt.Line2D([], [], color="0.3", lw=0.8, ls=(0, (2.5, 1.5)), label="PCA, same size"))
    ax.legend(
        handles=handles, frameon=False, fontsize=FONT_SIZE - 1, loc="lower right", handlelength=2.0, borderaxespad=0.2
    )
    for ext in ("pdf", "svg"):
        fig.savefig(OUT_DIR / f"{stem}.{ext}", bbox_inches="tight", pad_inches=0.02)
    fig.savefig(OUT_DIR / f"{stem}.png", dpi=300, bbox_inches="tight", pad_inches=0.02)
    plt.close(fig)


def main():
    table = pd.read_csv(OUT_DIR / "sweep_table.csv")
    pca = pd.read_csv(OUT_DIR / "pca_reference.csv")
    pca = pca[pca["code_size"].isin(SIZES)]
    runs = table[table["model"] != "release"]
    summary = seed_summary(table)
    summary.to_csv(OUT_DIR / "sweep_summary.csv", index=False)
    compact = compact_table(summary, table, pca)
    compact.to_csv(OUT_DIR / "ae_dim_sweep_table.csv", index=False)

    plot(summary, runs, pca, show_pca=True, stem="ae_dim_sweep")
    plot(summary, runs, pca, show_pca=False, stem="ae_dim_sweep_no_pca")

    release = table[table["model"] == "release"].set_index("modality")
    numbers = {
        "release": release[
            ["fve", "fve_typical", "median_unit_r2", "q25_unit_r2", "q75_unit_r2", "mse", "mse_typical", "n_test_units", "n_atypical_units"]
        ].to_dict(orient="index"),
        "sweep": {
            m: {
                int(row["code_size"]): {k: row[k] for k in row.index if k not in ("modality", "code_size")}
                for _, row in summary[summary["modality"] == m].iterrows()
            }
            for m in MODALITIES
        },
        "pca": {
            m: {
                int(row["code_size"]): {"fve_typical": row["fve_typical"], "median_unit_r2": row["median_unit_r2"]}
                for _, row in pca[pca["modality"] == m].iterrows()
            }
            for m in MODALITIES
        },
    }
    (OUT_DIR / "summary_numbers.json").write_text(json.dumps(numbers, indent=2), encoding="utf-8")
    with pd.option_context("display.width", 250, "display.max_columns", 20):
        print(compact)


if __name__ == "__main__":
    main()
