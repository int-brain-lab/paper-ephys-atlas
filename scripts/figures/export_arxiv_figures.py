"""Copy the generated figures into an Overleaf folder, under the names and numbers of the paper.

The figure scripts keep their historical names; this table maps each paper figure to the file its
script writes (under FIGURES_DIR unless the path is absolute). Figure 3 (landmarks) is made outside
this repository and is not copied.

    paper figure                     script                                 output
    Figure 1  dataset                figure1.py                             figure1_dataset_summary_cosmos_features_ibl_style.pdf
    Figure 2  interpolation          figure2.py                             figure2_ephys_atlas_interpolation.pdf
    Figure 3  landmarks              (external)                             --
    Figure 4  unit-level atlas       figure3.py                             figure3_unit_level_atlas.pdf
    Figure 5  putative cell types    ../unit_science/fig_merfish_c4.py      unit_science/figs/putative_merfish_c4.pdf
    Figure 6  auto-alignment         figure5.py                             figure5_auto_alignment.pdf
    Figure 7  ephys-only             figure6.py                             figure6_ephys_only_localization.pdf
    Figure S1 quality control        supp_fig_qc.py                         supp_fig_qc_filter.pdf
    Figure S2 interpolation ablation supp_fig1.py                           supplementary_figure1_interpolation_ablation_{coronal,sagittal}.pdf
    Figure S3 interpolation accuracy supp_fig_interpolation_evaluation.py   supp_fig_interpolation_evaluation.pdf
    Figure S4 unit-model validation  supp_fig2.py                           supp_figure2_unit_model_validation.pdf
    Figure S5 misaligned probe       supp_fig5.py                           supp_fig5_misaligned_probe_correction.pdf
    Figure S6 unit-level alignment   supp_fig6.py                           supp_fig6_unit_alignment.pdf
    Figure S7 alignment and QC       supp_fig_alignment_qc.py               supp_fig_alignment_qc.pdf

The cost-matrix schematic of the alignment (supp_fig4.py) is no longer in the paper; it is still
copied, as unused_dtw_cost_matrix_construction.pdf.

Settings at the top.
"""
import shutil
from pathlib import Path

from _release import figures_dir as FIGURES_DIR
from ephys_atlas.paths import RESULTS_DIR

# --- user-editable settings ---------------------------------------------------------------------
OVERLEAF_FIGURES = RESULTS_DIR / "overleaf" / "qc_pi_2026_10_28" / "arXiv_figures"  # destination folder
# -------------------------------------------------------------------------------------------------

FIGURES = {
    "figure1_dataset_summary_cosmos_features_ibl_style.pdf": "figure1_dataset_summary_cosmos_features_ibl_style.pdf",
    "figure2_ephys_atlas_interpolation.pdf": "figure2_ephys_atlas_interpolation.pdf",
    "figure4_unit_level_atlas.pdf": "figure3_unit_level_atlas.pdf",
    "figure5_putative_cell_types.pdf": RESULTS_DIR / "unit_science" / "figs" / "putative_merfish_c4.pdf",
    "figure6_auto_alignment.pdf": "figure5_auto_alignment.pdf",
    "figure7_ephys_only_localization.pdf": "figure6_ephys_only_localization.pdf",
    "supp_figure1_qc_filter.pdf": "supp_fig_qc_filter.pdf",
    "supp_figure2_interpolation_ablation_coronal.pdf": "supplementary_figure1_interpolation_ablation_coronal.pdf",
    "supp_figure2_interpolation_ablation_sagittal.pdf": "supplementary_figure1_interpolation_ablation_sagittal.pdf",
    "supp_figure3_interpolation_evaluation.pdf": "supp_fig_interpolation_evaluation.pdf",
    "supp_figure4_unit_model_validation.pdf": "supp_figure2_unit_model_validation.pdf",
    "unused_dtw_cost_matrix_construction.pdf": "supp_figure4_cost_matrix_construction.pdf",
    "supp_figure5_misaligned_probe_correction.pdf": "supp_fig5_misaligned_probe_correction.pdf",
    "supp_figure6_unit_alignment.pdf": "supp_fig6_unit_alignment.pdf",
    "supp_figure7_alignment_qc.pdf": "supp_fig_alignment_qc.pdf",
}


def main():
    OVERLEAF_FIGURES.mkdir(parents=True, exist_ok=True)
    for name, source in FIGURES.items():
        src = Path(source) if Path(source).is_absolute() else FIGURES_DIR / source
        if not src.exists():
            print(f"missing {src}")
            continue
        shutil.copy2(src, OVERLEAF_FIGURES / name)
        print(f"{name} <- {src}")


if __name__ == "__main__":
    main()
