"""The interpolation-methods table of the paper (held-out R² of the interpolation methods), as LaTeX, from the outputs of
heldout.py (release split, intervals) and cv_summary.py (five folds).

Prints the table and writes EVAL_DIR/interpolation_methods_table.tex.
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from _release import interpolation_evaluation_dir as EVAL_DIR  # noqa: E402

# Release-split method -> (row label, five-fold method or None).
ROWS = {
    "Region mean baseline": ("Region mean (Cosmos)", "Region mean baseline"),
    "Gaussian KDE 200 µm": (r"Gaussian smoothing, 200\,$\mu$m", "Smoothing 200 µm"),
    "Gaussian KDE 500 µm": (r"Gaussian smoothing, 500\,$\mu$m", "Smoothing 500 µm"),
    "Smoothing: one width chosen on validation (300 µm)": (r"Gaussian smoothing, one width (300\,$\mu$m)$^a$",
                                                          "Smoothing, width chosen on validation"),
    "Smoothing: one width per feature, chosen on validation": ("Gaussian smoothing, width per feature$^a$", None),
    "Smoothing: multi-scale combination, fitted on validation": ("Gaussian smoothing, combined widths$^a$", None),
    "Smoothing: adaptive width, chosen on validation": ("Gaussian smoothing, adaptive width$^a$", "Smoothing, adaptive width"),
    "Smoothing: best width per feature on the test set (oracle)": ("Gaussian smoothing, width per feature$^b$", None),
    "Ridge regression": ("Ridge regression", "Ridge regression"),
    "Interpolation: cellular only": ("Interpolation, cellular only$^c$", "cellular"),
    "Interpolation: molecular only": ("Interpolation, molecular only$^c$", "molecular"),
    "Interpolation: molecular + cellular": ("Interpolation, molecular + cellular", "molecular + cellular"),
}
MODEL = "Interpolation: molecular + cellular"


def main():
    b = pd.read_csv(EVAL_DIR / "heldout" / "bootstrap.csv")
    b = b[b["unit"] == "insertion"].set_index(["method", "group"])
    folds = pd.read_csv(EVAL_DIR / "cv" / "summary.csv")
    per_fold, pooled = folds[folds["fold"] != "pooled"], folds[folds["fold"] == "pooled"].set_index("method")
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lcccccc}",
        r"\toprule",
        r" & \multicolumn{5}{c}{Release split, 196 test insertions} & Five folds, 956 insertions \\",
        r"\cmidrule(lr){2-6}\cmidrule(lr){7-7}",
        r"Method & All (43) & LF (26) & AP (4) & Waveform (13) & Model minus method, all & All (43) \\",
        r"\midrule",
    ]
    for method, (label, fold_method) in ROWS.items():
        a = b.loc[(method, "all")]
        cells = [f"{a.r2:.3f} [{a.lo:.3f}, {a.hi:.3f}]"]
        cells += [f"{b.loc[(method, g), 'r2']:.3f}" for g in ("lf", "ap", "waveform")]
        cells.append("" if method == MODEL else f"{a.model_minus_method:+.3f} [{a.diff_lo:+.3f}, {a.diff_hi:+.3f}]")
        if fold_method is None:
            cells.append("")
        else:
            g = per_fold[per_fold["method"] == fold_method]["all"]
            cells.append(f"{pooled.loc[fold_method, 'all']:.3f} ({g.min():.3f}--{g.max():.3f})")
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}"]
    # A minus sign, not a hyphen, before negative numbers (never inside the "--" of a range).
    tex = re.sub(r"(?<=[\s\[(])-(?=\d)", "$-$", "\n".join(lines))
    (EVAL_DIR / "interpolation_methods_table.tex").write_text(tex + "\n", encoding="utf-8")
    print(tex)


if __name__ == "__main__":
    main()
