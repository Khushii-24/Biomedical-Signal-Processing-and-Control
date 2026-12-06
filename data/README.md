# Data

**CT images are not included.** Source: Kaggle, `nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone`
(CT kidney dataset: Normal, Cyst, Tumor, Stone). Dataset paper: https://pmc.ncbi.nlm.nih.gov/articles/PMC9259587
**Licence:** CC BY 4.0 (Attribution 4.0 International), as shown on the Kaggle dataset page (checked by the author). The images are not redistributed here; please cite the dataset paper:
Islam MN, Hasan M, Hossain M, Alam M, Rabiul G, Uddin MZ, Soylu A. *Vision transformer and explainable transfer learning models for auto detection of kidney cyst, stone and tumor from CT-radiography.* Scientific Reports. 2022 Jul 6;12(1):1-4.
Origin: PACS of hospitals in Dhaka, Bangladesh; coronal and axial slices.

Download: `kaggle datasets download -d nazmul0087/ct-kidney-dataset-normal-cyst-tumor-and-stone`

## Counts
12,446 images (5,077 Normal / 3,709 Cyst / 2,283 Tumor / 1,377 Stone). 517 exact duplicates removed -> 11,929.
ResNet50 embeddings, cosine distance < 0.03 linked -> 228 clusters. StratifiedGroupKFold, 7 folds, random_state 42:
5 train / 1 val / 1 test = 8,694 (163 clusters) / 1,489 (32) / 1,746 (33 clusters; 624 N, 532 C, 300 T, 290 S).
The clusters are near-duplicate-aware and cluster-disjoint, not patient-disjoint.

## splits/ (to be filled from the author's `release/` folder)
- `split_cluster_{train,val,test}.csv`: cluster split used for all main results.
- `split_random_{train,val,test}.csv`: random stratified split, same sizes (test 732 N / 481 C / 334 T / 199 S); 99.49% of its test clusters also occur in train.
- `attack_subset_test_idx.csv`: the 500 test images used for the strong sweeps (verified identical to the original `.pt`).
- `gradcam_subset.csv`: images used for the Grad-CAM tiers.
- `MANIFEST.sha256`: hashes (`python tools/make_manifest.py`).
