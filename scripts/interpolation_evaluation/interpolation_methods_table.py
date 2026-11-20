"""The interpolation-methods table of the paper (held-out R² of the interpolation methods), as LaTeX,
from paired.py: every method's R² on the release split, and each method minus the model on the same
test channels (all, and the sparsely sampled ones) with 95% intervals over resamples of the test
mice, on the release split and on the five folds pooled.

Prints the table and writes EVAL_DIR/interpolation_methods_table.tex.
"""
import re
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "figures"))
from _release import interpolation_evaluation_dir as EVAL_DIR  # noqa: E402

# Method -> row label.
ROWS = {
    "Region mean baseline": "Region mean (Cosmos)",
    "Region mean baseline (Beryl)": "Region mean (Beryl)",
    "Gaussian KDE 200 µm": r"Gaussian smoothing, 200\,$\mu$m",
    "Gaussian KDE 500 µm": r"Gaussian smoothing, 500\,$\mu$m",
    "Smoothing: one width chosen on validation (300 µm)": r"Gaussian smoothing, one width (300\,$\mu$m)$^a$",
    "Smoothing: one width per feature, chosen on validation": "Gaussian smoothing, width per feature$^a$",
    "Smoothing: multi-scale combination, fitted on validation": "Gaussian smoothing, combined widths$^a$",
    "Smoothing: adaptive width, chosen on validation": "Gaussian smoothing, adaptive width$^a$",
    "Smoothing: best width per feature on the test set (oracle)": "Gaussian smoothing, width per feature$^b$",
    "Ridge regression": "Ridge regression",
    "Interpolation: cellular only": "Context-conditioned NN, cellular only$^c$",
    "Interpolation: molecular only": "Context-conditioned NN, molecular only$^c$",
    "Interpolation: molecular + cellular": "Context-conditioned NN, molecular + cellular",
}
MODEL = "Interpolation: molecular + cellular"


def diff(t, method):
    if method not in t.index or method == MODEL:
        return ""
    r = t.loc[method]
    # Each method minus the model, as the interpolation accuracy figure draws it.
    return f"{-r.model_minus_method:+.3f} [{-r.diff_hi:+.3f}, {-r.diff_lo:+.3f}]"


def main():
    p = pd.read_csv(EVAL_DIR / "paired" / "paired.csv")

    def table(split, channels, group="all"):
        return p[(p["split"] == split) & (p["channels"] == channels) & (p["group"] == group)].set_index("method")

    every = {g: table("release", "all", g) for g in ("all", "lf", "ap", "waveform")}
    sparse, pooled = table("release", "sparse"), table("five folds pooled", "all")
    n, ns, npool = every["all"].iloc[0], sparse.iloc[0], pooled.iloc[0]
    lines = [
        r"{\footnotesize\setlength{\tabcolsep}{3pt}",
        r"\begin{tabular}{lccccccc}",
        r"\toprule",
        (rf" & \multicolumn{{6}}{{c}}{{Release split, {n.insertions} test insertions, {n.mice} mice}} & Five folds, "
         rf"{npool.insertions} insertions \\"),
        r"\cmidrule(lr){2-7}\cmidrule(lr){8-8}",
        r" & \multicolumn{4}{c}{$R^2$} & \multicolumn{2}{c}{Method minus model} & Method minus model \\",
        r"\cmidrule(lr){2-5}\cmidrule(lr){6-7}\cmidrule(lr){8-8}",
        r"Method & All (43) & LF (26) & AP (4) & Waveform (13) & All channels & Sparse channels$^d$ & All channels \\",
        r"\midrule",
    ]
    for method, label in ROWS.items():
        cells = [f"{every[g].loc[method, 'r2']:.3f}" for g in ("all", "lf", "ap", "waveform")]
        cells += [diff(every["all"], method), diff(sparse, method), diff(pooled, method)]
        lines.append(f"{label} & " + " & ".join(cells) + r" \\")
    lines += [r"\bottomrule", r"\end{tabular}", "}"]
    tex = re.sub(r"(?<=[\s\[(])-(?=\d)", "$-$", "\n".join(lines))  # a minus sign, not a hyphen
    (EVAL_DIR / "interpolation_methods_table.tex").write_text(tex + "\n", encoding="utf-8")
    print(tex)
    print(f"\n% sparse channels: {ns.test_channels:,} test channels of {ns.insertions} insertions in {ns.mice} mice")


if __name__ == "__main__":
    main()
