"""Copy the generated figures into the Overleaf folder, under the names their scripts give them.

Every figure script writes ``<script name>.pdf`` under FIGURES_DIR (interpolation_ablation.py one
file per view), and the paper includes the figures by these names, so reordering the figures renames
nothing. The putative cell types figure is written by scripts/unit_science/fig_merfish_c4.py and
copied as putative_cell_types.pdf. The DTW cost-matrix schematic (dtw_cost_matrix.py) is no longer
in the paper but is still copied. The landmarks figure is made outside this repository.

Settings at the top.
"""
import shutil

from _release import figures_dir as FIGURES_DIR
from ephys_atlas.paths import RESULTS_DIR

# --- user-editable settings ---------------------------------------------------------------------
OVERLEAF_FIGURES = RESULTS_DIR / "overleaf" / "2026_11_08_from_zip" / "arXiv_figures"  # destination folder
# -------------------------------------------------------------------------------------------------

# Main figures, then supplementary ones, in the order of the paper.
FIGURES = [
    "dataset_summary.pdf",
    "channel_interpolation.pdf",
    "unit_level_atlas.pdf",
    "putative_cell_types.pdf",
    "auto_alignment.pdf",
    "ephys_only_localization.pdf",
    "qc_filter.pdf",
    "interpolation_ablation_coronal.pdf",
    "interpolation_ablation_sagittal.pdf",
    "interpolation_accuracy.pdf",
    "unit_model_validation.pdf",
    "misaligned_probe_correction.pdf",
    "unit_alignment.pdf",
    "alignment_qc.pdf",
    "dtw_cost_matrix.pdf",
]
# Figures written elsewhere than FIGURES_DIR/<name>.
SOURCES = {"putative_cell_types.pdf": RESULTS_DIR / "unit_science" / "figs" / "putative_merfish_c4.pdf"}


def main():
    OVERLEAF_FIGURES.mkdir(parents=True, exist_ok=True)
    for name in FIGURES:
        src = SOURCES.get(name, FIGURES_DIR / name)
        if not src.exists():
            print(f"missing {src}")
            continue
        shutil.copy2(src, OVERLEAF_FIGURES / name)
        print(f"{name} <- {src}")


if __name__ == "__main__":
    main()
