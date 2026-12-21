# Can Classical Image Restoration Help SAM 2 See Through Surgical Smoke?

*Digital Image Processing course project, United International University*

We test whether two classical restoration methods, the dark channel prior (DCP) and CLAHE, help a YOLO11n + SAM 2.1 pipeline segment surgical instruments in smoky laparoscopic frames.

<p>
<img src="https://img.shields.io/badge/course-Digital%20Image%20Processing-2563EB">
<img src="https://img.shields.io/badge/dataset-CholecSeg8k-0F766E">
<img src="https://img.shields.io/badge/models-YOLO11n%20%2B%20SAM%202.1-7C3AED">
<img src="https://img.shields.io/badge/evaluation-4--fold%20video%20CV-D97706">
</p>

**Contents:** [Main finding](#main-finding) · [Pipeline](#pipeline) · [Dataset](#dataset) · [Method](#method) · [Results](#results) · [Detailed results](#detailed-results) · [Figures](#figures) · [Hugging Face](#hugging-face) · [How to run](#how-to-run) · [Repository structure](#repository-structure) · [Limitations](#limitations) · [Citation](#citation) · [Team](#team)

## Main finding

**Restoration helps the detector, not the segmenter.**

- **DCP before YOLO helps under smoke.** It raises frame Dice by **+11.1 points** on ambient L3 (13/16 videos improve), **+16.3** on diffusion L3 (14/16) and **+7.6** on mismatch L2 (15/16). Only the mismatch L2 gain is significant after Holm correction.
- **DCP before SAM 2 never helps.** On clean frames it costs **−0.26 points**, and **0/16** videos improve (Holm p = 0.002).
- **The detector is the bottleneck.** About **95%** of the Dice lost compared with perfect boxes comes from instruments that YOLO missed.
- **Realistic frame mix** (mostly clean frames, some smoke): DCP before YOLO gives **0.754** frame Dice, no restoration gives **0.736**, and perfect boxes give **0.917**.
- **Better image quality does not mean better segmentation.** On heavy smoke, DCP raises PSNR from **10.4 to 20.0 dB**, but SAM 2 Dice does not change.

## Pipeline

![Pipeline](figures/pipeline.svg)

*Blue boxes are classical DIP steps. Restoration is tested in front of the detector (A), the segmenter (B), both, or neither.*

## Dataset

- **CholecSeg8k** ([kaggle.com/datasets/newslab/cholecseg8k](https://www.kaggle.com/datasets/newslab/cholecseg8k)). These are laparoscopic cholecystectomy frames with pixel-level labels, taken from Cholec80. The instrument classes are grasper and L-hook.
- We used the **16 videos with tools** and **4-fold video-level cross-validation**: no video appears in both training and test data. In total there are **1,000 test frames**.
- **Credit:** W.-Y. Hong et al., "CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80", [arXiv:2012.12453](https://arxiv.org/abs/2012.12453) (2020), licensed [CC BY-NC-SA 4.0](https://creativecommons.org/licenses/by-nc-sa/4.0/). The dataset is for **non-commercial research use only**. This repository does not include any of its images.

## Method

1. **Degradation.** We add synthetic ambient smoke, diffusion smoke, model-mismatch smoke and blood occlusion to clean frames. The smoke levels are set against real smoke using the mean dark channel inside the field of view:
   - **Level 1** is typical real smoke (0.201 vs. 0.204).
   - **Level 2** is close to the heaviest real smoke in the dataset (0.301 vs. about 0.31).
   - **Level 3** is heavier than any real smoke. We use it as a stress test.
2. **Restoration** (`src/dip_lib2.py`). We use DCP (with a guided filter) and CLAHE, both restricted to the circular field-of-view mask. We also test a quality gate that applies DCP only when the dark channel is above a threshold learned from the data.
3. **Detection.** YOLO11n is fine-tuned on **clean frames only**, separately for each fold.
4. **Segmentation.** SAM 2.1 hiera-tiny is used **zero-shot**, with box prompts from YOLO, or from the ground truth for the oracle.
5. **Evaluation.** We measure frame Dice and instance Dice, detection AP50, and PSNR/SSIM. We test video-level differences with a paired Wilcoxon signed-rank test, correct for multiple tests with Holm, and give bootstrap confidence intervals.

The project has three experiments:
- **Exp 02**: SAM 2 with ground-truth boxes, to test restoration on its own.
- **Exp 03**: the full YOLO + SAM 2 pipeline, run once per fold.
- **Exp 04**: pools the 4 folds (16 videos).

## Results

Here is pooled frame Dice over the 16 videos, from `results/exp04/frame_dice.csv`:

| Condition | Perfect boxes (oracle) | No restoration | DCP before YOLO | DCP before SAM 2 | CLAHE (both) |
|---|---|---|---|---|---|
| clean | 0.927 | 0.781 | 0.784 | 0.779 | 0.776 |
| ambient smoke L3 | 0.918 | 0.647 | 0.757 | 0.648 | 0.695 |
| diffusion smoke L3 | 0.914 | 0.576 | 0.739 | 0.577 | 0.621 |
| mismatch smoke L2 | 0.883 | 0.576 | 0.651 | 0.574 | 0.547 |

| Comparison with no restoration (16 videos) | Gain (Dice points) | Videos improved | Holm p |
|---|---|---|---|
| DCP before YOLO, ambient L3 | +11.1 | 13/16 | not significant |
| DCP before YOLO, diffusion L3 | +16.3 | 14/16 | not significant |
| DCP before YOLO, mismatch L2 | +7.6 | 15/16 | significant |
| DCP before SAM 2, clean | −0.26 | 0/16 | 0.002 |

The full tables are in `results/`:
- `exp02/`: SAM 2 with ground-truth boxes, plus PSNR, SSIM and statistics
- `exp03/fold0` … `fold3/`: per-fold detection, Dice and the gap split
- `exp04/`: the pooled results

All values are rounded as they were displayed in the notebooks.

## Detailed results

Every value below is copied from the CSV files in `results/` (rounded as printed in the notebooks).

### Exp 02 · SAM 2 with ground-truth boxes (600 frames)

With perfect boxes, restoration changes SAM 2 Dice by less than one point in almost every condition.

**Mean Dice** (`results/exp02/dice_mean.csv`)

| Condition | None | DCP | CLAHE | DCP + CLAHE |
|---|---|---|---|---|
| clean | 0.920 | 0.917 | 0.920 | 0.919 |
| ambient L1 | 0.918 | 0.917 | 0.918 | 0.917 |
| ambient L2 | 0.916 | 0.914 | 0.917 | 0.915 |
| ambient L3 | 0.908 | 0.908 | 0.911 | 0.908 |
| diffusion L1 | 0.919 | 0.917 | 0.919 | 0.918 |
| diffusion L2 | 0.916 | 0.915 | 0.917 | 0.917 |
| diffusion L3 | 0.906 | 0.911 | 0.911 | 0.913 |
| mismatch L1 | 0.905 | 0.902 | 0.905 | 0.902 |
| mismatch L2 | 0.873 | 0.869 | 0.872 | 0.868 |
| mismatch L3 | 0.734 | 0.734 | 0.741 | 0.741 |
| blood L1 | 0.911 | 0.906 | 0.911 | 0.907 |
| blood L2 | 0.890 | 0.883 | 0.890 | 0.885 |
| blood L3 | 0.841 | 0.831 | 0.845 | 0.836 |

**Change vs no restoration, in Dice points** (`results/exp02/dice_change_vs_none_points.csv`)

| Condition | DCP | CLAHE | DCP + CLAHE |
|---|---|---|---|
| clean | -0.29 | -0.04 | -0.16 |
| ambient L1 | -0.10 | -0.05 | -0.13 |
| ambient L2 | -0.14 | 0.09 | -0.09 |
| ambient L3 | -0.05 | 0.28 | 0.03 |
| diffusion L1 | -0.12 | 0.03 | -0.04 |
| diffusion L2 | -0.08 | 0.17 | 0.10 |
| diffusion L3 | 0.49 | 0.53 | 0.72 |
| mismatch L1 | -0.31 | -0.04 | -0.32 |
| mismatch L2 | -0.34 | -0.11 | -0.44 |
| mismatch L3 | 0.01 | 0.69 | 0.73 |
| blood L1 | -0.45 | -0.02 | -0.33 |
| blood L2 | -0.68 | 0.01 | -0.50 |
| blood L3 | -1.08 | 0.35 | -0.51 |

**Image quality is not task quality.** PSNR and SSIM barely track Dice (`psnr_ssim_vs_dice_spearman.csv`), and simple quality measures cannot predict failure (`rq3_quality_measures_vs_dice.csv`):

| Metric | Spearman ρ with Dice |
|---|---|
| PSNR | 0.149 |
| SSIM | 0.219 |

| Quality measure | Spearman ρ with Dice | AUROC for failure |
|---|---|---|
| dark channel | -0.050 | 0.554 |
| saturation | 0.022 | 0.566 |
| rms contrast | 0.133 | 0.584 |
| laplacian var | -0.205 | 0.600 |

**Smoke calibration** (`real_vs_synthetic_smoke_medians.csv`): median image statistics of real and synthetic smoke.

| Group | Dark channel | Saturation | RMS contrast | Laplacian var. |
|---|---|---|---|---|
| real clean-ish (below median) | 0.136 | 0.554 | 0.220 | 0.008 |
| real smoky (top 120) | 0.204 | 0.372 | 0.190 | 0.006 |
| clean | 0.140 | 0.505 | 0.211 | 0.007 |
| ambient L1 | 0.201 | 0.406 | 0.192 | 0.006 |
| ambient L2 | 0.301 | 0.288 | 0.163 | 0.004 |
| ambient L3 | 0.498 | 0.151 | 0.108 | 0.002 |
| diffusion L3 | 0.321 | 0.330 | 0.215 | 0.003 |
| mismatch L2 | 0.337 | 0.290 | 0.136 | 0.004 |
| mismatch L3 | 0.430 | 0.221 | 0.094 | 0.008 |

**Real smoky frames** (`real_smoke_dice.csv`): on 120 real smoky frames, DCP lowers SAM 2 Dice; CLAHE is neutral.

| Group | None | DCP | CLAHE | Gated |
|---|---|---|---|---|
| low_haze | 0.9149 | 0.9132 | 0.9170 | 0.9149 |
| real_smoky | 0.9162 | 0.9109 | 0.9158 | 0.9162 |

### Exp 03 · YOLO + SAM 2 pipeline, one fold at a time (250 test frames each)

Each fold tests 4 videos it never saw in training. Tables show clean frames and the heaviest conditions; the full tables are in `results/exp03/foldN/`.

<details>
<summary><b>Fold 0</b> · test videos 01, 20, 27, 43</summary>

YOLO is strong here (clean AP50 0.847). DCP before YOLO raises recall under smoke, but the frame-Dice effect is mixed: it helps mismatch L2 (0.708 → 0.764) and slightly lowers ambient L3 (0.822 → 0.805). The gate never switched on.

**Detection** (`detection_ap50_recall.csv`)

| Condition | AP50 none | AP50 DCP | AP50 CLAHE | Recall (CLAHE → both) | Recall (DCP → YOLO) | Recall (none) |
|---|---|---|---|---|---|---|
| clean | 0.847 | 0.857 | 0.835 | 0.862 | 0.869 | 0.857 |
| ambient L3 | 0.813 | 0.840 | 0.820 | 0.829 | 0.854 | 0.822 |
| diffusion L3 | 0.791 | 0.823 | 0.803 | 0.837 | 0.847 | 0.807 |
| mismatch L2 | 0.658 | 0.753 | 0.469 | 0.490 | 0.769 | 0.666 |
| mismatch L3 | 0.014 | 0.024 | 0.005 | 0.013 | 0.038 | 0.015 |
| blood L3 | 0.088 | 0.075 | 0.087 | 0.221 | 0.209 | 0.226 |

**Frame Dice** (`frame_dice.csv`)

| Condition | Oracle (GT boxes) | None | DCP → YOLO | DCP → SAM 2 | DCP → both | CLAHE → both | Gated |
|---|---|---|---|---|---|---|---|
| clean | 0.940 | 0.845 | 0.856 | 0.844 | 0.854 | 0.864 | 0.845 |
| ambient L3 | 0.930 | 0.822 | 0.805 | 0.821 | 0.804 | 0.834 | 0.822 |
| diffusion L3 | 0.931 | 0.796 | 0.817 | 0.797 | 0.816 | 0.835 | 0.796 |
| mismatch L2 | 0.901 | 0.708 | 0.764 | 0.706 | 0.762 | 0.590 | 0.708 |
| mismatch L3 | 0.750 | 0.019 | 0.089 | 0.020 | 0.091 | 0.023 | 0.019 |
| blood L3 | 0.869 | 0.366 | 0.344 | 0.358 | 0.337 | 0.361 | 0.366 |

![Fold 0 pipeline Dice](figures/exp03_fold0_pipeline_dice.png)

![Fold 0 gap and detection](figures/exp03_fold0_gap_and_detection.png)

</details>

<details>
<summary><b>Fold 1</b> · test videos 12, 24, 28, 48</summary>

The largest gains: DCP before YOLO lifts heavy-smoke frame Dice the most of any fold. The gate never switched on.

**Detection** (`detection_ap50_recall.csv`)

| Condition | AP50 none | AP50 DCP | AP50 CLAHE | Recall (CLAHE → both) | Recall (DCP → YOLO) | Recall (none) |
|---|---|---|---|---|---|---|
| clean | 0.777 | 0.788 | 0.759 | 0.778 | 0.814 | 0.798 |
| ambient L3 | 0.549 | 0.783 | 0.649 | 0.672 | 0.805 | 0.560 |
| diffusion L3 | 0.455 | 0.758 | 0.530 | 0.546 | 0.784 | 0.468 |
| mismatch L2 | 0.463 | 0.572 | 0.488 | 0.507 | 0.606 | 0.479 |
| mismatch L3 | 0.078 | 0.136 | 0.157 | 0.163 | 0.144 | 0.078 |
| blood L3 | 0.142 | 0.147 | 0.171 | 0.241 | 0.236 | 0.229 |

**Frame Dice** (`frame_dice.csv`)

| Condition | Oracle (GT boxes) | None | DCP → YOLO | DCP → SAM 2 | DCP → both | CLAHE → both | Gated |
|---|---|---|---|---|---|---|---|
| clean | 0.926 | 0.834 | 0.845 | 0.832 | 0.842 | 0.820 | 0.834 |
| ambient L3 | 0.916 | 0.664 | 0.844 | 0.665 | 0.845 | 0.761 | 0.664 |
| diffusion L3 | 0.915 | 0.513 | 0.794 | 0.513 | 0.795 | 0.583 | 0.513 |
| mismatch L2 | 0.878 | 0.592 | 0.692 | 0.590 | 0.687 | 0.619 | 0.592 |
| mismatch L3 | 0.703 | 0.078 | 0.163 | 0.076 | 0.159 | 0.176 | 0.078 |
| blood L3 | 0.862 | 0.297 | 0.299 | 0.293 | 0.296 | 0.287 | 0.297 |

![Fold 1 pipeline Dice](figures/exp03_fold1_pipeline_dice.png)

![Fold 1 gap and detection](figures/exp03_fold1_gap_and_detection.png)

</details>

<details>
<summary><b>Fold 2</b> · test videos 17, 25, 35, 52</summary>

The weakest fold: YOLO misses about a third of tools even on clean frames (clean AP50 0.645). DCP before YOLO still helps under smoke.

**Detection** (`detection_ap50_recall.csv`)

| Condition | AP50 none | AP50 DCP | AP50 CLAHE | Recall (CLAHE → both) | Recall (DCP → YOLO) | Recall (none) |
|---|---|---|---|---|---|---|
| clean | 0.645 | 0.670 | 0.601 | 0.634 | 0.703 | 0.670 |
| ambient L3 | 0.432 | 0.599 | 0.418 | 0.432 | 0.634 | 0.442 |
| diffusion L3 | 0.369 | 0.553 | 0.388 | 0.396 | 0.584 | 0.380 |
| mismatch L2 | 0.385 | 0.446 | 0.362 | 0.380 | 0.469 | 0.389 |
| mismatch L3 | 0.000 | 0.067 | 0.007 | 0.010 | 0.073 | 0.000 |
| blood L3 | 0.074 | 0.069 | 0.054 | 0.142 | 0.149 | 0.158 |

**Frame Dice** (`frame_dice.csv`)

| Condition | Oracle (GT boxes) | None | DCP → YOLO | DCP → SAM 2 | DCP → both | CLAHE → both | Gated |
|---|---|---|---|---|---|---|---|
| clean | 0.916 | 0.566 | 0.563 | 0.564 | 0.561 | 0.544 | 0.566 |
| ambient L3 | 0.909 | 0.390 | 0.544 | 0.397 | 0.545 | 0.369 | 0.545 |
| diffusion L3 | 0.901 | 0.335 | 0.521 | 0.339 | 0.530 | 0.336 | 0.416 |
| mismatch L2 | 0.870 | 0.347 | 0.428 | 0.346 | 0.428 | 0.313 | 0.385 |
| mismatch L3 | 0.687 | 0.003 | 0.071 | 0.003 | 0.071 | 0.012 | 0.071 |
| blood L3 | 0.863 | 0.210 | 0.193 | 0.206 | 0.191 | 0.169 | 0.210 |

![Fold 2 pipeline Dice](figures/exp03_fold2_pipeline_dice.png)

![Fold 2 gap and detection](figures/exp03_fold2_gap_and_detection.png)

</details>

<details>
<summary><b>Fold 3</b> · test videos 18, 26, 37, 55</summary>

YOLO is strongest here (clean AP50 0.908). DCP helps heavy smoke but slightly lowers clean frames; the gate switched on and protected clean frames.

**Detection** (`detection_ap50_recall.csv`)

| Condition | AP50 none | AP50 DCP | AP50 CLAHE | Recall (CLAHE → both) | Recall (DCP → YOLO) | Recall (none) |
|---|---|---|---|---|---|---|
| clean | 0.908 | 0.893 | 0.930 | 0.932 | 0.899 | 0.912 |
| ambient L3 | 0.661 | 0.849 | 0.789 | 0.793 | 0.852 | 0.663 |
| diffusion L3 | 0.669 | 0.811 | 0.736 | 0.741 | 0.817 | 0.671 |
| mismatch L2 | 0.600 | 0.699 | 0.608 | 0.618 | 0.715 | 0.608 |
| mismatch L3 | 0.051 | 0.074 | 0.033 | 0.035 | 0.088 | 0.055 |
| blood L3 | 0.309 | 0.252 | 0.330 | 0.431 | 0.394 | 0.444 |

**Frame Dice** (`frame_dice.csv`)

| Condition | Oracle (GT boxes) | None | DCP → YOLO | DCP → SAM 2 | DCP → both | CLAHE → both | Gated |
|---|---|---|---|---|---|---|---|
| clean | 0.926 | 0.880 | 0.874 | 0.876 | 0.869 | 0.875 | 0.880 |
| ambient L3 | 0.916 | 0.711 | 0.837 | 0.710 | 0.834 | 0.816 | 0.834 |
| diffusion L3 | 0.910 | 0.660 | 0.826 | 0.658 | 0.826 | 0.728 | 0.680 |
| mismatch L2 | 0.881 | 0.656 | 0.722 | 0.653 | 0.716 | 0.666 | 0.654 |
| mismatch L3 | 0.751 | 0.074 | 0.093 | 0.075 | 0.092 | 0.046 | 0.092 |
| blood L3 | 0.859 | 0.478 | 0.446 | 0.468 | 0.438 | 0.431 | 0.478 |

![Fold 3 pipeline Dice](figures/exp03_fold3_pipeline_dice.png)

![Fold 3 gap and detection](figures/exp03_fold3_gap_and_detection.png)

</details>

### Exp 04 · All 4 folds combined (16 videos, 1,000 test frames)

**Detection** (`results/exp04/detection_ap50_recall.csv`): DCP raises YOLO recall under heavy smoke.

| Condition | AP50 none | AP50 DCP | AP50 CLAHE | Recall (CLAHE → both) | Recall (DCP → YOLO) | Recall (none) |
|---|---|---|---|---|---|---|
| clean | 0.809 | 0.815 | 0.800 | 0.818 | 0.833 | 0.823 |
| ambient L1 | 0.801 | 0.819 | 0.793 | 0.809 | 0.837 | 0.815 |
| ambient L2 | 0.774 | 0.810 | 0.775 | 0.790 | 0.831 | 0.787 |
| ambient L3 | 0.625 | 0.782 | 0.689 | 0.702 | 0.799 | 0.633 |
| diffusion L1 | 0.804 | 0.816 | 0.788 | 0.805 | 0.834 | 0.817 |
| diffusion L2 | 0.755 | 0.801 | 0.751 | 0.770 | 0.818 | 0.768 |
| diffusion L3 | 0.586 | 0.751 | 0.632 | 0.648 | 0.772 | 0.595 |
| mismatch L1 | 0.778 | 0.811 | 0.788 | 0.808 | 0.836 | 0.794 |
| mismatch L2 | 0.536 | 0.632 | 0.497 | 0.512 | 0.653 | 0.547 |
| mismatch L3 | 0.038 | 0.075 | 0.054 | 0.059 | 0.088 | 0.041 |
| blood L1 | 0.748 | 0.743 | 0.721 | 0.754 | 0.773 | 0.773 |
| blood L2 | 0.539 | 0.520 | 0.511 | 0.585 | 0.602 | 0.613 |
| blood L3 | 0.163 | 0.142 | 0.172 | 0.275 | 0.260 | 0.280 |

**Frame Dice for every variant** (`results/exp04/frame_dice.csv`)

| Condition | Oracle (GT boxes) | None | DCP → YOLO | DCP → SAM 2 | DCP → both | CLAHE → both | Gated | Gated (YOLO) |
|---|---|---|---|---|---|---|---|---|
| clean | 0.927 | 0.781 | 0.784 | 0.779 | 0.782 | 0.776 | 0.781 | 0.782 |
| ambient L1 | 0.926 | 0.782 | 0.789 | 0.780 | 0.786 | 0.770 | 0.782 | 0.789 |
| ambient L2 | 0.924 | 0.758 | 0.776 | 0.756 | 0.775 | 0.756 | 0.758 | 0.776 |
| ambient L3 | 0.918 | 0.647 | 0.757 | 0.648 | 0.757 | 0.695 | 0.716 | 0.757 |
| diffusion L1 | 0.926 | 0.782 | 0.786 | 0.781 | 0.784 | 0.765 | 0.782 | 0.786 |
| diffusion L2 | 0.924 | 0.745 | 0.782 | 0.744 | 0.782 | 0.744 | 0.745 | 0.780 |
| diffusion L3 | 0.914 | 0.576 | 0.739 | 0.577 | 0.742 | 0.621 | 0.601 | 0.738 |
| mismatch L1 | 0.915 | 0.762 | 0.775 | 0.759 | 0.771 | 0.766 | 0.762 | 0.776 |
| mismatch L2 | 0.883 | 0.576 | 0.651 | 0.574 | 0.648 | 0.547 | 0.585 | 0.651 |
| mismatch L3 | 0.723 | 0.044 | 0.104 | 0.043 | 0.103 | 0.064 | 0.065 | 0.104 |
| blood L1 | 0.919 | 0.748 | 0.746 | 0.744 | 0.741 | 0.722 | 0.748 | 0.746 |
| blood L2 | 0.903 | 0.628 | 0.621 | 0.621 | 0.614 | 0.597 | 0.628 | 0.618 |
| blood L3 | 0.863 | 0.338 | 0.320 | 0.331 | 0.315 | 0.312 | 0.338 | 0.321 |

**Instance Dice for every variant** (`results/exp04/instance_dice.csv`)

| Condition | Oracle (GT boxes) | None | DCP → YOLO | DCP → SAM 2 | DCP → both | CLAHE → both | Gated | Gated (YOLO) |
|---|---|---|---|---|---|---|---|---|
| clean | 0.919 | 0.754 | 0.762 | 0.751 | 0.760 | 0.746 | 0.754 | 0.754 |
| ambient L1 | 0.918 | 0.746 | 0.763 | 0.745 | 0.762 | 0.736 | 0.746 | 0.759 |
| ambient L2 | 0.915 | 0.719 | 0.755 | 0.718 | 0.754 | 0.719 | 0.720 | 0.755 |
| ambient L3 | 0.909 | 0.578 | 0.722 | 0.579 | 0.722 | 0.641 | 0.657 | 0.722 |
| diffusion L1 | 0.919 | 0.748 | 0.761 | 0.746 | 0.760 | 0.733 | 0.748 | 0.755 |
| diffusion L2 | 0.916 | 0.704 | 0.744 | 0.704 | 0.744 | 0.705 | 0.704 | 0.740 |
| diffusion L3 | 0.907 | 0.549 | 0.700 | 0.549 | 0.703 | 0.595 | 0.571 | 0.699 |
| mismatch L1 | 0.905 | 0.720 | 0.752 | 0.717 | 0.750 | 0.727 | 0.720 | 0.752 |
| mismatch L2 | 0.873 | 0.484 | 0.572 | 0.482 | 0.569 | 0.446 | 0.490 | 0.572 |
| mismatch L3 | 0.728 | 0.034 | 0.069 | 0.034 | 0.068 | 0.048 | 0.052 | 0.069 |
| blood L1 | 0.911 | 0.696 | 0.694 | 0.692 | 0.691 | 0.675 | 0.696 | 0.692 |
| blood L2 | 0.891 | 0.526 | 0.513 | 0.520 | 0.508 | 0.502 | 0.526 | 0.511 |
| blood L3 | 0.845 | 0.212 | 0.197 | 0.208 | 0.195 | 0.210 | 0.212 | 0.198 |

**Where the Dice is lost**, no restoration (`results/exp04/rq1_gap_split.csv`): almost all of the gap to perfect boxes comes from missed tools.

| Condition | Oracle | Deployed | Gap | From missed tools | From mask errors | Miss rate |
|---|---|---|---|---|---|---|
| clean | 0.919 | 0.754 | 0.166 | 0.157 | 0.009 | 0.177 |
| ambient L1 | 0.918 | 0.746 | 0.172 | 0.163 | 0.009 | 0.185 |
| ambient L2 | 0.915 | 0.719 | 0.196 | 0.186 | 0.011 | 0.213 |
| ambient L3 | 0.909 | 0.578 | 0.331 | 0.320 | 0.011 | 0.367 |
| diffusion L1 | 0.919 | 0.748 | 0.171 | 0.161 | 0.010 | 0.183 |
| diffusion L2 | 0.916 | 0.704 | 0.212 | 0.202 | 0.010 | 0.232 |
| diffusion L3 | 0.907 | 0.549 | 0.358 | 0.350 | 0.008 | 0.405 |
| mismatch L1 | 0.905 | 0.720 | 0.186 | 0.176 | 0.010 | 0.206 |
| mismatch L2 | 0.873 | 0.484 | 0.390 | 0.379 | 0.011 | 0.453 |
| mismatch L3 | 0.728 | 0.034 | 0.693 | 0.692 | 0.001 | 0.959 |
| blood L1 | 0.911 | 0.696 | 0.215 | 0.201 | 0.014 | 0.227 |
| blood L2 | 0.891 | 0.526 | 0.365 | 0.337 | 0.028 | 0.387 |
| blood L3 | 0.845 | 0.212 | 0.633 | 0.602 | 0.031 | 0.720 |

**Video-level statistics** (`results/exp04/stats_video_level_det_dcp_sam_dcp_gated_det.csv`): gain in frame Dice points vs no restoration, 95% bootstrap CI, Wilcoxon p, Holm-corrected p, videos improved out of 16. `*` = significant after Holm correction.

| Condition | Variant | Gain | 95% CI | p | Holm p | Improved | Sig. |
|---|---|---|---|---|---|---|---|
| clean | DCP → YOLO | 0.2995 | [-1.3772, 1.9102] | 0.7820 | 1.0000 | 7/16 |  |
| clean | DCP → SAM 2 | -0.2551 | [-0.3550, -0.1625] | <0.0001 | 0.0024 | 0/16 | * |
| clean | Gated (YOLO) | 0.0579 | [-0.5006, 0.5963] | 0.7213 | 1.0000 | 6/16 |  |
| ambient L1 | DCP → YOLO | 0.6926 | [-1.4505, 3.3882] | 0.9799 | 1.0000 | 9/16 |  |
| ambient L1 | DCP → SAM 2 | -0.1653 | [-0.3022, -0.0427] | 0.0443 | 1.0000 | 4/16 |  |
| ambient L1 | Gated (YOLO) | 0.7181 | [-1.0807, 2.8196] | 0.6909 | 1.0000 | 9/16 |  |
| ambient L2 | DCP → YOLO | 1.7919 | [-1.4896, 4.8737] | 0.4637 | 1.0000 | 9/16 |  |
| ambient L2 | DCP → SAM 2 | -0.2116 | [-0.4401, -0.0338] | 0.0535 | 1.0000 | 5/16 |  |
| ambient L2 | Gated (YOLO) | 1.7919 | [-1.4967, 4.8735] | 0.4637 | 1.0000 | 9/16 |  |
| ambient L3 | DCP → YOLO | 11.0539 | [4.7781, 17.6056] | 0.0034 | 0.2216 | 13/16 |  |
| ambient L3 | DCP → SAM 2 | 0.1387 | [-0.0845, 0.3810] | 0.4332 | 1.0000 | 10/16 |  |
| ambient L3 | Gated (YOLO) | 11.0539 | [4.7604, 17.4932] | 0.0034 | 0.2216 | 13/16 |  |
| diffusion L1 | DCP → YOLO | 0.3648 | [-1.4334, 2.3039] | 0.9399 | 1.0000 | 7/16 |  |
| diffusion L1 | DCP → SAM 2 | -0.1360 | [-0.2420, -0.0386] | 0.0182 | 1.0000 | 4/16 |  |
| diffusion L1 | Gated (YOLO) | 0.3907 | [-0.7354, 1.6038] | 0.9096 | 1.0000 | 7/16 |  |
| diffusion L2 | DCP → YOLO | 3.6928 | [1.2406, 6.1936] | 0.0443 | 1.0000 | 10/16 |  |
| diffusion L2 | DCP → SAM 2 | -0.0716 | [-0.3261, 0.1565] | 0.5282 | 1.0000 | 5/16 |  |
| diffusion L2 | Gated (YOLO) | 3.4606 | [0.9296, 6.2745] | 0.0691 | 1.0000 | 9/16 |  |
| diffusion L3 | DCP → YOLO | 16.3332 | [8.6274, 24.4343] | 0.0013 | 0.0905 | 14/16 |  |
| diffusion L3 | DCP → SAM 2 | 0.1148 | [-0.1806, 0.4129] | 0.6685 | 1.0000 | 8/16 |  |
| diffusion L3 | Gated (YOLO) | 16.1979 | [8.4349, 24.1209] | 0.0013 | 0.0905 | 14/16 |  |
| mismatch L1 | DCP → YOLO | 1.2459 | [-2.3539, 5.0021] | 0.4954 | 1.0000 | 9/16 |  |
| mismatch L1 | DCP → SAM 2 | -0.3028 | [-0.5438, -0.0492] | 0.0131 | 0.7855 | 3/16 |  |
| mismatch L1 | Gated (YOLO) | 1.3336 | [-2.2334, 5.0761] | 0.4637 | 1.0000 | 9/16 |  |
| mismatch L2 | DCP → YOLO | 7.5593 | [5.2851, 9.8339] | 0.0001 | 0.0046 | 15/16 | * |
| mismatch L2 | DCP → SAM 2 | -0.1870 | [-0.3080, -0.0455] | 0.0214 | 1.0000 | 4/16 |  |
| mismatch L2 | Gated (YOLO) | 7.5593 | [5.3127, 9.7932] | 0.0001 | 0.0046 | 15/16 | * |
| mismatch L3 | DCP → YOLO | 6.0234 | [3.0337, 9.6009] | 0.0012 | 0.0869 | 13/16 |  |
| mismatch L3 | DCP → SAM 2 | -0.0242 | [-0.1369, 0.0520] | 0.6744 | 1.0000 | 5/16 |  |
| mismatch L3 | Gated (YOLO) | 6.0234 | [2.9354, 9.4838] | 0.0012 | 0.0869 | 13/16 |  |
| blood L1 | DCP → YOLO | -0.2048 | [-1.8323, 1.7532] | 0.4954 | 1.0000 | 7/16 |  |
| blood L1 | DCP → SAM 2 | -0.4027 | [-0.7085, -0.1323] | 0.0092 | 0.5787 | 3/16 |  |
| blood L1 | Gated (YOLO) | -0.1231 | [-0.9271, 0.4960] | 0.9528 | 1.0000 | 5/16 |  |
| blood L2 | DCP → YOLO | -0.7179 | [-2.6525, 1.5241] | 0.2114 | 1.0000 | 5/16 |  |
| blood L2 | DCP → SAM 2 | -0.7482 | [-1.0640, -0.4666] | <0.0001 | 0.0024 | 0/16 | * |
| blood L2 | Gated (YOLO) | -1.0289 | [-2.3527, 0.0481] | 0.1688 | 1.0000 | 4/16 |  |
| blood L3 | DCP → YOLO | -1.7708 | [-3.8581, 0.2297] | 0.1167 | 1.0000 | 4/16 |  |
| blood L3 | DCP → SAM 2 | -0.6563 | [-0.9577, -0.3852] | <0.0001 | 0.0024 | 0/16 | * |
| blood L3 | Gated (YOLO) | -1.6648 | [-3.6070, -0.2068] | 0.1097 | 1.0000 | 3/16 |  |

### Comparison · which variant wins?

Frame Dice from `results/exp04/frame_dice.csv`. The best deployable variant (oracle excluded) in each column is in **bold**.

| Variant | clean | ambient L3 | diffusion L3 | mismatch L2 | blood L3 |
|---|---|---|---|---|---|
| None | 0.781 | 0.647 | 0.576 | 0.576 | **0.338** |
| DCP → YOLO | **0.784** | **0.757** | 0.739 | **0.651** | 0.320 |
| DCP → SAM 2 | 0.779 | 0.648 | 0.577 | 0.574 | 0.331 |
| DCP → both | 0.782 | **0.757** | **0.742** | 0.648 | 0.315 |
| CLAHE → both | 0.776 | 0.695 | 0.621 | 0.547 | 0.312 |
| Gated | 0.781 | 0.716 | 0.601 | 0.585 | **0.338** |
| Gated (YOLO) | 0.782 | **0.757** | 0.738 | **0.651** | 0.321 |
| Oracle (GT boxes) | 0.927 | 0.918 | 0.914 | 0.883 | 0.863 |

- **Best:** DCP in front of YOLO (alone, with the detector gate, or in front of both) wins every smoke condition.
- **Never helps:** DCP in front of SAM 2 alone stays within 0.001 of no restoration at best, and is lower in 11 of 13 conditions.
- **Nothing helps:** blood occlusion is not haze; on blood L3 no restoration beats doing nothing.

## Figures

**Where the Dice is lost (16 videos).** Almost all of the gap to perfect boxes comes from tools that YOLO missed.

![RQ1 gap split](figures/exp04_gap_split.png)

**Pipeline frame Dice for each degradation and variant (4-fold cross-validation).**

![Pipeline Dice](figures/exp04_pipeline_dice.png)

**SAM 2 with ground-truth boxes. Restoration barely changes Dice.**

![Dice vs severity](figures/exp02_dice_vs_severity.png)

**Real vs. synthetic smoke image statistics, used to set the smoke levels.**

![Real vs synthetic smoke](figures/exp02_real_vs_synthetic_smoke.png)

**Quality gate (Exp 02).**

![Gated DCP](figures/exp02_gated_dcp.png)

**Example degradations and restorations (Exp 02).**

![Restoration example](figures/exp02_restoration_example.png)

**Real smoky frames found in CholecSeg8k (Exp 02).**

![Real smoke candidates](figures/exp02_real_smoke_candidates.png)

The per-fold figures are under each fold in [Detailed results](#detailed-results); every figure is in [`figures/`](figures/).

## Hugging Face

The full-precision results and the YOLO models for each fold are at:
**https://huggingface.co/Istiak134822/dip-surgical-smoke**

- `results/exp02_calibrated/`
- `results/exp03_yolo_sam2_fold{0,1,2,3}/`
- `results/exp04_crossval_combined/`
- `models/yolo11n_cholecseg8k/fold{0,1,2,3}_best.pt`

## How to run

The notebooks were written for Kaggle.

1. Create a Kaggle notebook with a **GPU T4** accelerator and **Internet on**, and add the input dataset **newslab/cholecseg8k**.
2. Add a Kaggle secret holding a Hugging Face write token, labelled `HF_TOKEN` or `dip1`. Then change `HF_REPO` in the settings cell to your own repository.
3. Run the notebooks in this order:
   1. `notebooks/02_sam2_gtbox_calibrated_smoke.ipynb`. Exp 03 reads its gate threshold from this notebook's results.
   2. `notebooks/03_yolo_sam2_fold0.ipynb` … `fold3.ipynb`. They are identical except for `FOLD` in the settings cell.
   3. `notebooks/04_combine_folds.ipynb`. It downloads the four fold results from Hugging Face.

The notebooks clone SAM 2 from GitHub and download the SAM 2.1 tiny checkpoint themselves. Each notebook writes its own copy of `dip_lib2.py`; `src/dip_lib2.py` is the same code, kept for reading. To install the dependencies locally, run `pip install -r requirements.txt`.

## Repository structure

```
dip-surgical-smoke/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/                 # executed Kaggle notebooks (Exp 02, Exp 03 × 4 folds, Exp 04)
├── src/
│   └── dip_lib2.py            # degradation, DCP, CLAHE, quality measures, FOV mask
├── figures/                   # pipeline diagram + all plots from the notebook outputs
└── results/
    ├── exp02/                 # SAM 2 with ground-truth boxes
    ├── exp03/fold0 … fold3/   # YOLO + SAM 2, one folder per fold
    └── exp04/                 # pooled over the 4 folds
```

## Limitations

- **Synthetic smoke.** All degradations are synthetic. Only levels 1–2 are matched to real smoke, using the dark channel.
- **Small data from one dataset.** There are only 16 videos, all from CholecSeg8k.
- **YOLO quality varies a lot between folds.** Fold 2 is much weaker than the others. YOLO was also trained on clean frames only.
- **One model size and one smoke seed.** We used only SAM 2 tiny and only one random seed for the smoke.
- **Strict statistics.** Holm correction with n = 16 videos is strict, so some large gains are not significant.
- **The gate is not shown to be safe on real smoke.** The dark-channel gate switched on only in folds 2 and 3, and never on real smoky frames.

## Citation

If you use this work, please also cite the dataset:

```bibtex
@misc{hong2020cholecseg8k,
  title  = {CholecSeg8k: A Semantic Segmentation Dataset for Laparoscopic Cholecystectomy Based on Cholec80},
  author = {W.-Y. Hong and C.-L. Kao and Y.-H. Kuo and J.-R. Wang and W.-L. Chang and C.-S. Shih},
  year   = {2020},
  eprint = {2012.12453},
  archivePrefix = {arXiv}
}
```

## Team

Jakaira, Shohag, Shawon, Istiak, Fahad, Nafu
