# Adversarial robustness and Grad-CAM explanation stability in kidney CT classification

Code and data release for the *Biomedical Signal Processing and Control* paper
(repository: https://github.com/Khushii-24/Biomedical-Signal-Processing-and-Control).

## Status: read this first
This is a **code-and-results release, not a one-command pipeline.** The code was written and run in Google Colab notebooks
(three accounts in parallel) and was extracted from them into `src/`. The extracted functions have **not** been executed outside Colab.
Training is **not bit-reproducible**: the same ResNet50 recipe gave 0.797 and 0.867 test accuracy in two runs. Grad-CAM sessions
used `CUBLAS_WORKSPACE_CONFIG=":4096:8"`, `cudnn.deterministic=True`, `cudnn.benchmark=False` and ReLU `inplace=False`.

What has been checked from the released files:
- `results/tables/table2_defended_sweep_worstcase.csv` is rebuilt from 9 named sweep CSVs in `results/sweeps/` (see the last cell of `scripts/09_make_tables_figures.py`) and matches the raw files.
- `CustomCNN` (with the 4th MaxPool) loads the seed-0 CNN checkpoints and reproduces test accuracy 0.7847 (baseline) and 0.7239 (defended), run by the author in Colab.
- `data/splits/attack_subset_test_idx.csv` has 500 unique indices and equals the original index file (same indices, same order).

Everything else is "provided as the code used to produce" the tables and figures.

## Dataset and splits
See `data/README.md`. CT images are not redistributed. Split files and the 500-image attack subset are in `data/splits/`.

## Model checkpoints
Not in this repository (VGG16 files are ~537 MB). They are archived on Zenodo: **DOI: TO BE ADDED**; SHA-256 per file: **TO BE ADDED**.

## Which paper table/figure comes from where
| Paper item | Script (planned) | Inputs in this repo | Output |
|---|---|---|---|
| Tables 2-3 accuracy (cluster + random split) | `04_eval_accuracy` | `data/splits/*`, checkpoints (Zenodo) | `results/tables/table1_*` |
| Table 4 worst-case sweeps | `05_eval_sweep`, `09_make_tables_figures` (last cell regenerates table2 and the figure) | `results/sweeps/strong_sweep_*.csv` | `table2_defended_sweep_worstcase.csv`, robust-accuracy figure |
| Tables 5-6 SSIM / IoU / Spearman | `06_gradcam_metrics` | `results/metrics/gradcam*_metrics_*.csv` | `table3_*` |
| Table 7 fooled vs unfooled / collapse | `06_gradcam_metrics` | `results/metrics/resnet_collapse_diag_v2.csv` | `table4_*` |
| Figs 1-5 | `09_make_tables_figures` | tables above | `results/figures/` |
| Tables 8-9 ResNet50 common protocol | `03_train_common_trades` | `results/sweeps/strong_sweep_RES_common_*` | - |
| Tables 10-12 train fit, adv train vs val, ResNet50 s2 | `08_train_fit_diagnostics` | `results/tables/table_*` (10 from a CSV; 11 and 12 transcribed from the paper, see `results/PROVENANCE.csv`) | - |

## How the scripts are organised
`scripts/00_make_splits.py` ... `09_make_tables_figures.py` follow the paper's pipeline. They are **the notebook cells that produced the results**, collected per step, de-duplicated, with Colab shell and Drive lines removed, each marked `# source: <notebook>, cell <n>`. They are not clean command-line programs:
- they run in notebook order and some cells need variables created by earlier cells or by another script (data frames, loaders, model objects);
- the same cell may appear once with the arguments of one seed or model, and has to be re-run with the others;
- cells from the pre-cluster-split era and cells marked invalid (`_INVALID`, `_OLD`, `_INPROGRESS`, ...) were left out, but some exploratory cells remain;
- they have been checked for valid Python syntax only. **They have not been run as scripts.**
Set `DATA_DIR` and `OUT_DIR` (see `src/config.py`) before use. The only part regenerated and checked from released files is the last cell of script 09 (table2 and the robust-accuracy figure).

## Open checks before release
1. ~~CustomCNN architecture~~ resolved: the version with four MaxPool layers reproduces the paper (seed 0: 0.7847 / 0.7239); see `CONFLICTS.md`.
2. Names that appear more than once with different content are listed in `CONFLICTS.md`.
3. `adversarial_train_common` and `trades_train` were generated with `derive()` and must be written out explicitly.
4. ~~Dataset licence~~ confirmed CC BY 4.0 (see `data/README.md`). The `LICENSE` copyright line currently reads `Khushi2684`; replace with the full name if preferred.
5. Paper Table 12 reports 0.020 (worst of three attacks, test subset, ResNet50 seed 2, eps 4/255) while the main sweep gives 0.018: harmonise.

## Not released
Checkpoints (Zenodo), CT images, Drive links, the unverified VGG16 common-protocol runs, void or superseded files (old split, `*_INVALID*`, `*_OLD*`, `*_INPROGRESS*`).
