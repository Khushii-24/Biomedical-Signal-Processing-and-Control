# CONFLICTS: names defined more than once in the notebooks

Rule used: for each name, take the last definition in the newest notebook that defines it (priority acc6(1) > acc5(1) > acc7 > acc6 > acc5 > acc4 > acc3 > acc2 > acc1). The notebooks are linear working histories, so an earlier definition in the same notebook may be what an earlier run used. **The extracted code is therefore the final definition, not guaranteed to be the definition live at every training run.**

## 1. Resolved: CustomCNN had two architectures
Two definitions exist: with a final MaxPool2d(2) after the 4th conv block (acc1 cell 17; final sessions acc5(1), acc6(1)) and without it (acc1 cell 114). Test by the author on the released checkpoints (cluster split, seed 0):

| architecture | baseline test acc | defended test acc |
|---|---|---|
| with 4th MaxPool | 0.7847 | 0.7239 |
| without 4th MaxPool | 0.7583 | 0.6884 |

Paper values are .785 / .724, so **the version with the 4th MaxPool is the released one.** The other version appears in the notebooks but did not produce the checkpoints (it was only checked on seed 0).

## 2. Real functional differences (final one kept)

- `adversarial_train`: three different functions share the name. Kept: `adversarial_train(name, seed, epochs, lr, ...)` (v2 cluster-split trainer). The old-split trainers (`adversarial_train(model, wrapped_model, ...)`, acc1-acc7 / acc2) produced void old-split results and are not released.
- `margin_pgd`: final = `(model, x, y, eps, steps=50, restarts=3)` (strong sweeps). Older single-restart versions with `(w, x, y, eps, steps)` (acc1-acc7, placeholder in the Grad-CAM sessions) are not kept; the Grad-CAM attack uses `margin_pgd_train`.
- `build`: final acc6(1) version wraps `_build_orig` with `relu_off` (ReLU inplace off for Grad-CAM determinism). `_build_orig` is the 13-line version of acc1 cell 150, written out explicitly in `src/models.py`.
- `adversarial_train_common` and `trades_train` are not in any notebook as `def`; they were created through `derive()` (acc7) from source text. They need to be written out explicitly before `scripts/03_train_common_trades.py` exists.

## 3. Cosmetic differences only (docstring, comment, formatting)

`NormalizedModel`, `set_bn_eval`, `make_train_loader` (comment; the `train_aug` loader is the one kept), `gradcam`, `topk_iou`, `eval_ckpt`, `load_w`, `cluster_boot`.

## 4. All names whose last definition differs between notebooks

| name | kept from | versions (hash: notebooks whose last definition it is) |
|---|---|---|
| `CustomCNN` | acc6(1) (93141e) | 38f9f2: acc1, acc2, acc3, acc4, acc5, acc6, acc7; 93141e: acc5(1), acc6(1) |
| `NormalizedModel` | acc6(1) (1e561e) | 1139e9: acc1, acc2, acc3, acc4, acc5, acc6, acc7; 1e561e: acc5(1), acc6(1) |
| `acc_on` | acc5(1) (8e3326) | 8e3326: acc1, acc3, acc4, acc5, acc5(1), acc6, acc7; b814e3: acc2 |
| `adversarial_train` | acc6(1) (dcaf58) | dcaf58: acc1, acc3, acc4, acc5, acc5(1), acc6, acc6(1), acc7; eb1188: acc2 |
| `boot_ci` | acc5(1) (52edd4) | 477323: acc1, acc3, acc4, acc5, acc6, acc7; d484f5: acc2; 52edd4: acc5(1) |
| `build` | acc6(1) (6a47cf) | ff22e6: acc1, acc2, acc3, acc7; 95c92e: acc4, acc5, acc5(1), acc6; 6a47cf: acc6(1) |
| `cam_of` | acc7 (647c2f) | ce9dd6: acc1; 647c2f: acc2, acc3, acc4, acc5, acc6, acc7 |
| `cl_ci` | acc5(1) (144884) | 78272a: acc2; 144884: acc5(1) |
| `cl_paired` | acc6 (f3b5b8) | 55e868: acc2; f3b5b8: acc4, acc5, acc6 |
| `cluster_boot` | acc6(1) (d8cb92) | cb9753: acc1, acc2, acc3, acc4, acc5, acc6, acc7; d8cb92: acc5(1), acc6(1) |
| `compute_gradcam_metrics` | acc6(1) (e15b7c) | ff1ea0: acc2; e3805a: acc3, acc7; e15b7c: acc4, acc5, acc5(1), acc6, acc6(1) |
| `eval_ckpt` | acc6(1) (c1e95a) | 593a9c: acc1, acc2, acc3, acc4, acc5, acc6, acc7; c1e95a: acc5(1), acc6(1) |
| `eval_ckpt2` | acc2 (8fe613) | dc3683: acc1; 8fe613: acc2 |
| `gradcam` | acc6(1) (aebadd) | cbc2fd: acc1; aebadd: acc2, acc3, acc4, acc5, acc5(1), acc6, acc6(1), acc7 |
| `ld` | acc7 (73ec96) | 73ec96: acc1, acc3, acc4, acc5, acc6, acc7; 4d41da: acc2 |
| `load_res` | acc6 (7e9414) | 5af6fe: acc4, acc5; 7e9414: acc6 |
| `load_w` | acc6(1) (8b5f5f) | a0343a: acc1, acc3, acc4, acc5, acc6; 8b5f5f: acc2, acc5(1), acc6(1), acc7 |
| `make_train_loader` | acc6(1) (1ff478) | 959b68: acc1, acc2, acc3, acc4, acc5, acc6, acc7; 1ff478: acc5(1), acc6(1) |
| `margin_pgd` | acc6(1) (70f16e) | 1c11d1: acc1; d04ac2: acc2, acc3, acc7; fa9283: acc4, acc5, acc6; 70f16e: acc5(1), acc6(1) |
| `pick` | acc7 (d26888) | d26888: acc1, acc3, acc4, acc5, acc6, acc7; a34d3b: acc2 |
| `preds` | acc7 (1bccff) | 1bccff: acc1, acc3, acc4, acc5, acc6, acc7; 188a21: acc2 |
| `set_bn_eval` | acc6(1) (d1f3f0) | 3c4d54: acc1, acc2, acc3, acc4, acc5, acc6, acc7; d1f3f0: acc5(1), acc6(1) |
| `signflip_p` | acc7 (14d153) | 14d153: acc1, acc3, acc4, acc5, acc6, acc7; bae364: acc2 |
| `target_layer` | acc7 (a472df) | a472df: acc1, acc3, acc4, acc5, acc6, acc7; e4b60b: acc2 |
| `topk_iou` | acc6(1) (a41e4a) | 3fa086: acc1; a41e4a: acc2, acc3, acc4, acc5, acc5(1), acc6, acc6(1), acc7 |
| `vs` | acc7 (f039f6) | a0c50b: acc1, acc2; f039f6: acc3, acc7 |
