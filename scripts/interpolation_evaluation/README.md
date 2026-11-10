# Evaluation of the channel-level interpolation model

How good the interpolation is: panel d of the channel interpolation figure, the interpolation accuracy figure, the interpolation-methods table and the numbers of the Results paragraph on held-out accuracy, all printed by `scripts/paper_numbers.py`.

Outputs go to `RESULTS_DIR/interpolation_evaluation/<CHANNEL_MODEL_TAG>/` (`_release.interpolation_evaluation_dir`). The figure scripts read them from there.

| Script | What it does | Outputs |
|---|---|---|
| `heldout.py` | On the release split: every method of the channel interpolation figure (panel d) per test channel; Gaussian smoothing at kernel widths from 25 µm to 2 mm, and the best smoothers the validation insertions choose (one width, a width per feature, a combination of widths, an adaptive width) with the test-set oracle; the replicability ceiling from training channels of other mice within 25 to 200 µm; the cross-mouse variogram; 95% intervals over 10,000 resamples of the test insertions (and of sessions) | `heldout/` |
| `density.py` | Accuracy against the number of training insertions within 500 µm: as sampled, and controlled (all but k nearby insertions removed, on the test channels with at least 16 or 64). `counts.npz` (training insertions near each test channel) defines the sparsely sampled channels of `paired.py`; the curves are printed by `paper_numbers.py` and are not in a figure | `density/` |
| `cv_folds.py` | Five-fold cross-validation by session: retrains the full, molecular-only and cellular-only models with the released settings and scores the region and ridge baselines per fold | `cv/` |
| `cv_summary.py` | Smoothing baselines of every fold (the smoother of the channel interpolation figure, width and adaptive rule chosen on the fold's validation insertions) and the fold summary | `cv/summary.csv`, `cv/scores_final.csv` |
| `paired.py` | The comparison of the figures and the text: every method's R² and the full model minus each method on the same test channels, with 95% intervals over 10,000 resamples of the test mice; on all test channels, on the sparsely sampled ones (at most two training insertions within 500 µm) and in each density bin; on the release split, on the five folds pooled and in each fold (point values); the share of mice on which the model is better | `paired/paired.csv` |
| `common.py` | Data, neighbour draws as the release predicts (identical to `SpatialEncoder.predict_xyz`), the smoothers, the bootstrap | |

Run in this order: `heldout.py`, then `density.py` and `cv_folds.py`, then `cv_summary.py`, then `paired.py` (a few minutes, CPU only). Then make the figures with `scripts/figures/channel_interpolation.py` and `scripts/figures/interpolation_accuracy.py`, and the numbers with `scripts/paper_numbers.py`.

Typical times on a laptop GPU: `heldout.py` 20 min, `density.py` 40 min, `cv_folds.py` 10 to 20 min per training (15 trainings), `cv_summary.py` 30 min. Every step caches what it has computed and resumes.

Requirements: ibleatools with the W45 prediction options (`SpatialEncoder.prediction_options`, ibleatools 6ce0340 or later) and the data of the feature release.

Smoother: up to 500 µm on the release split, the exact smoother of `interpolation_ablation.GaussianKDEPredictor` (Gaussian truncated to a 3-sigma ball; the nearest channel when the ball is empty), so that the 200 and 500 µm baselines are those of the interpolation ablation figure. Wider kernels, and the five folds, use `common.GridSmoother`, an FFT version of the same kernel, which matches the exact one to 0.0004 R² at 200 and 500 µm.
