# Review of extracted figures and tables

Review date: 2026-12-21. This was a read-only review: no notebook, figure or CSV was edited, re-run or re-saved, and no number was changed.
Problems are reported here, not fixed.

## 1. Checks made

| # | Check | How | Result |
|---|-------|-----|--------|
| 1 | PNG files are complete | For all 19 PNGs: checked the PNG signature, the CRC of every chunk, that the IEND chunk is present, and that the image data decompresses | All 19 pass |
| 2 | PNG files are readable | Opened and looked at all 19 images | All open and show the full plot. Layout issues are listed in section 4 |
| 3 | CSV equals the notebook table | Compared 9 CSVs (3 per experiment) with the notebook's `text/plain` table output, cell by cell. I used the plain-text output on purpose: the CSVs were made from the HTML output, so this check does not reuse the same parser | 9/9 match, 1,826 cells in total |
| 4 | The comparison can find errors | Ran the comparison on purpose against the wrong table (fold-0 `frame_dice.csv` against the instance-Dice output) | 91 of 104 cells reported as different, so the check works |
| 5 | Pooled Exp 04 agrees with Exp 03 | Each fold has 250 test frames, so pooled frame Dice should be the average of the 4 folds | `frame_dice.csv`: all 91 cells within 0.0005 (rounding). `instance_dice.csv`: differs by up to 0.018. This is expected, because pooled instance Dice is weighted by each fold's number of tool instances |
| 6 | No error outputs | Searched every output of all 6 notebooks for the `error` type, and searched stderr and text for Traceback, Error, failed or skipped | No errors. Every Hugging Face upload printed `uploaded to …` |
| 7 | Fold numbers | (done in session 2) `FOLD = N` and `exp03_yolo_sam2_foldN` match the file names | Correct |

### Tables compared value by value

| Experiment | CSV | Size (rows × columns) | Result |
|------------|-----|------|--------|
| exp02 | `results/exp02/dice_mean.csv` | 13 × 5 | match |
| exp02 | `results/exp02/stats_restoration_gain_tests.csv` | 39 × 12 | match |
| exp02 | `results/exp02/real_vs_synthetic_smoke_medians.csv` | 9 × 5 | match (see 3.3) |
| exp03 fold0 | `results/exp03/fold0/detection_ap50_recall.csv` | 13 × 7 | match |
| exp03 fold0 | `results/exp03/fold0/frame_dice.csv` | 13 × 8 | match |
| exp03 fold0 | `results/exp03/fold0/rq1_gap_split.csv` | 26 × 9 | match |
| exp04 | `results/exp04/frame_dice.csv` | 13 × 9 | match |
| exp04 | `results/exp04/rq1_gap_split.csv` | 39 × 8 | match |
| exp04 | `results/exp04/stats_video_level_det_dcp_sam_dcp_gated_det.csv` | 39 × 10 | match |

## 2. Inventory

### Figures (19, all in `figures/`)

| File | Size (px) | Shows |
|------|-----------|-------|
| exp02_dice_vs_severity.png | 1989×440 | SAM 2 Dice vs. level for 4 degradation types × 4 restorations |
| exp02_gated_dcp.png | 1290×420 | DCP gain by dark-channel quintile; none, always DCP and gated DCP |
| exp02_restoration_example.png | 2490×594 | One frame under each degradation; restorations with SAM 2 masks; FOV mask |
| exp02_real_smoke_candidates.png | 2390×934 | The 40 real frames with the highest dark channel |
| exp02_real_vs_synthetic_smoke.png | 1684×426 | Dark channel, saturation and RMS contrast for real vs. synthetic smoke |
| exp03_fold{0,1,2,3}_pipeline_dice.png | 2090×449 | Frame Dice of each pipeline variant vs. level |
| exp03_fold{0,1,2,3}_gap_and_detection.png | 1489×449 | RQ1 gap split; RQ2 AP50 |
| exp03_fold{0,1,2,3}_example.png | 1990×312 | One test frame: YOLO boxes and SAM 2 masks |
| exp04_pipeline_dice.png | 2090×449 | Frame Dice over 16 videos (4-fold cross-validation) |
| exp04_gap_split.png | 989×430 | RQ1 gap split over 16 videos |

### Tables (46 CSVs)

- `results/exp02/` (11): dice_mean, dice_change_vs_none_points, psnr_db, ssim, morphology_dice_change_points, stats_restoration_gain_tests, gated_dcp_policy_dice, rq3_quality_measures_vs_dice, psnr_ssim_vs_dice_spearman, real_vs_synthetic_smoke_medians, real_smoke_dice
- `results/exp03/fold0` … `fold3` (7 each): detection_ap50_recall, instance_dice, frame_dice, gate_on_share, rq1_gap_split, stats_clip_level_gains_partial, c4_morphology_frame_dice_change_points
- `results/exp04/` (7): detection_ap50_recall, frame_dice, instance_dice, rq1_gap_split, gated_det_gate_on_share, stats_video_level_partial, stats_video_level_det_dcp_sam_dcp_gated_det

## 3. Problems in the extracted files

1. **Five tables are incomplete.** Pandas displayed only the first and last 5 rows of these tables, so only those rows were in the notebook output:
   - `exp03/fold{0-3}/stats_clip_level_gains_partial.csv`: 10 of 65 rows
   - `exp04/stats_video_level_partial.csv`: 10 of 78 rows

   The full tables exist only in the notebooks' own output files: `stats_pipeline_gains.csv` and `pooled_stats_video_level.csv` on Kaggle/Hugging Face.
   The 5 `*_partial.csv` files were deleted from this repository after this review.
2. **All CSV values are rounded** as they were displayed, mostly to 3 or 4 decimals. Many p-values show as `0.000`, which hides the real size. For exact values, use the full-precision CSVs the notebooks uploaded to Hugging Face.
3. **One label in a CSV differs from the notebook text.** In `exp02/real_vs_synthetic_smoke_medians.csv`, the notebook shows the labels `real clean-ish\n(below median)` and `real smoky\n(top 120)`. In session 2, the `\n` in the CSV was changed to a space. Only these two label strings differ; every number is the same.

## 4. Figure issues (readability and layout)

1. **exp02_restoration_example.png**: the last two panels of the bottom row are empty, and there is a wide blank band under the bottom row.
2. **exp03_fold1_example.png and exp03_fold3_example.png**: boxes that touch the top of the image have their YOLO labels (class and confidence) drawn over the panel title, so they can't be read. In fold 0 the `L-hook 0.83` label is also at the top edge and hard to read.
3. **exp03_fold{0,2}_example.png**: the "clean" panel shows Dice 0.00, meaning YOLO found no tool on the clean frame. In fold 0 it then finds the tool under heavy smoke (Dice 0.93). In fold 2, "no restoration" is 0.00 as well. As examples these work against the point being made.
4. **All exp03 example figures**: the code comment says "none vs gated pipeline", but the panels show "DCP for both". No panel shows the gated pipeline.
5. **Lines drawn on top of each other**: in `exp03_fold0_pipeline_dice.png` and `exp03_fold1_pipeline_dice.png`, "gated" is identical to "none" (see 5.2). The navy line covers the grey "none" line completely, so "none" is in the legend but can't be seen. Other curves also sit on top of each other: det_dcp/both_dcp, and in `exp04_pipeline_dice.png` the red gated_det line covers det_dcp/both_dcp.
6. **exp02_gated_dcp.png**: the value labels for negative bars are placed well below the bar ends. The legend covers the lower part of the "clean" bars. This is minor.
7. **exp02_real_smoke_candidates.png**: many tiles are almost the same frame from the same clip (video27 and video52 repeat a lot). Several of the top candidates (video55, video37) look like bright glare from the tool or light, not smoke.

## 5. Results that look inconsistent (worth checking before writing the report)

1. **The real-smoke test of gated DCP shows nothing.** In Exp 02 the gate threshold is 0.357. The dark channel of every real smoky candidate is between 0.23 and 0.31, so it is below the threshold. The notebook prints `share of frames where the gate turned DCP on = 0.00` for both groups. As a result, the `gated` column in `real_smoke_dice.csv` is identical to `none` by construction. It is not evidence that gating is safe on real frames.
2. **The gate is never on in folds 0 and 1.** The Exp 03 gate thresholds, learned from Exp 02 data with the test videos left out, are 0.572, 0.582, 0.368 and 0.360 for folds 0 to 3. In folds 0 and 1 the gate never switches on (`gate_on_share.csv` is all 0). So all of the "gated" effect in Exp 03 and in the pooled Exp 04 results comes from folds 2 and 3.
3. **The "calibrated to real smoke" claim is only partly supported.** The notebook title says the smoke levels are calibrated to real smoke. But in `real_vs_synthetic_smoke_medians.csv`, real smoky frames have a median dark channel of 0.204, which matches only ambient L1 (0.201). Ambient L2 is 0.301 and L3 is 0.498, and diffusion L3 and mismatch L2/L3 are 0.32–0.43. All of these are above the highest real candidate (0.31).
4. **Fold 2 is an outlier.** Its clean frame Dice with no restoration is about 0.56, compared with 0.83–0.88 in the other folds. Its clean AP50 is 0.647. Yet its validation mAP50 was 0.918, so there is a large gap between validation and test. Fold 3 is the opposite: validation mAP50 was 0.675, but it has the best test results. Fold 3 uses different validation videos (video17, video35 instead of video18, video37), because video18 and video37 are test videos in that fold. The pooled Exp 04 numbers average over these very different folds.
5. **YOLO training length differs by fold.** Folds 1 and 2 stopped early (36 and 33 epochs). Folds 0 and 3 ran the full 40 epochs.
6. **All 4 fold notebooks ran in one kernel session.** The execution counts run on from one notebook to the next: fold 0 is 12–33, fold 1 is 34–55, fold 2 is 56–77 and fold 3 is 78–99. Variables could have carried over from one fold to the next. The cells I read reset the main state (`GATE_THR = None`, the YOLO dataset folder is rebuilt, the split comes from `FOLD`), but I did not check every variable.
7. **A PSNR of 99.00 is a placeholder.** In `exp02/psnr_db.csv`, `clean L0 / none` = 99.00 dB. It comes from `p = 99.0 if mse < 1e-10`: the image is identical to the reference, so the real PSNR would be infinite. The report should not quote it as a measured value. The PSNR–Dice correlation leaves out clean frames, so this value doesn't affect it.
