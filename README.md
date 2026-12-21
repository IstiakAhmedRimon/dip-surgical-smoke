# Can Classical Image Restoration Help SAM 2 See Through Surgical Smoke?

*Digital Image Processing course project, United International University*

We test whether two classical restoration methods, the dark channel prior (DCP) and CLAHE, help a YOLO11n + SAM 2.1 pipeline segment surgical instruments in smoky laparoscopic frames.

## Main finding

**Restoration helps the detector, not the segmenter.**

- **DCP before YOLO helps under smoke.** It raises frame Dice by **+11.1 points** on ambient L3 (13/16 videos improve), **+16.3** on diffusion L3 (14/16) and **+7.6** on mismatch L2 (15/16). Only the mismatch L2 gain is significant after Holm correction.
- **DCP before SAM 2 never helps.** On clean frames it costs **−0.26 points**, and **0/16** videos improve (Holm p = 0.002).
- **The detector is the bottleneck.** About **95%** of the Dice lost compared with perfect boxes comes from instruments that YOLO missed.
- **Realistic frame mix** (mostly clean frames, some smoke): DCP before YOLO gives **0.754** frame Dice, no restoration gives **0.736**, and perfect boxes give **0.917**.
- **Better image quality does not mean better segmentation.** On heavy smoke, DCP raises PSNR from **10.4 to 20.0 dB**, but SAM 2 Dice does not change.

## Pipeline

```
 CholecSeg8k frame
        │
        ▼
 synthetic degradation ── ambient / diffusion / model-mismatch smoke, blood (levels 1–3)
        │
        ├──► [restoration A: none | DCP | CLAHE] ──► YOLO11n ──► boxes ─┐
        │                                                              ▼
        └──► [restoration B: none | DCP | CLAHE] ──────────────► SAM 2.1 hiera-tiny
                                                                       │ (box prompts, zero-shot)
                                                                       ▼
                                                            instrument masks ──► Dice vs ground truth

 Variants: none · det_dcp (A = DCP) · sam_dcp (B = DCP) · both_dcp · both_clahe ·
           gated (DCP only when the dark channel is high) · oracle (ground-truth boxes)
```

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

## Figures

**Where the Dice is lost (16 videos).** Almost all of the gap to perfect boxes comes from tools that YOLO missed.

![RQ1 gap split](figures/exp04_gap_split.png)

**Pipeline frame Dice for each degradation and variant (4-fold cross-validation).**

![Pipeline Dice](figures/exp04_pipeline_dice.png)

**SAM 2 with ground-truth boxes. Restoration barely changes Dice.**

![Dice vs severity](figures/exp02_dice_vs_severity.png)

**Real vs. synthetic smoke image statistics, used to set the smoke levels.**

![Real vs synthetic smoke](figures/exp02_real_vs_synthetic_smoke.png)

The per-fold figures and the other figures are in [`figures/`](figures/).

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
├── REVIEW.md                  # review of the extracted figures and tables
├── requirements.txt
├── .gitignore
├── notebooks/                 # executed Kaggle notebooks (Exp 02, Exp 03 × 4 folds, Exp 04)
├── src/
│   └── dip_lib2.py            # degradation, DCP, CLAHE, quality measures, FOV mask
├── figures/                   # all plots, extracted from the notebook outputs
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

## Team

Jakaira, Shohag, Shawon, Istiak, Fahad, Nafu
