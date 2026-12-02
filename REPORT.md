# Malaria Cell Detection — Small Verified Run
## Complete Report
**Notebook:** `malaria-detection-99-7.ipynb` (42 code cells, 0 markdown cells, executed end-to-end, no errors)
**Date of this report:** 2 December 2026
**Seed used everywhere:** 42
**What this run does:** the baseline is a convolutional neural network trained on the full 27,559-image dataset, which needs a GPU and the full dataset. Neither is available here, so this run uses the documented small verified run instead: handcrafted features (HOG + colour histograms) + PCA + Logistic Regression / SVM on a stratified subsample of 988 images (495 Parasitized, 493 Uninfected). Everything in this report is measured on that subsample — the 99.7% figure is from the baseline's CNN, not a number this run measured, and it is not presented as verified here.
**No-markdown rebuild (2 December 2026, user rule):** the notebook is 42 code cells only (0 markdown cells), each EDA code cell starting with a short `print("EDA N")` line. It was executed end-to-end and the best verified test accuracy is 0.7778 (SVM rbf, n=198).
---
## 1. Dataset and model
| Item | Detail |
|---|---|
| Dataset used | Malaria Cell Images Dataset — 27,559 images in 2 classes (Parasitized 13,780; Uninfected 13,779 in the download listing; the zip contains a second copy, 55,116 files in total) |
| Subsample used here | **988 images**: 495 Parasitized + 493 Uninfected, drawn with seed 42 (500 per class requested; 12 files shared a filename with the archive's second copy and overwrote each other on extraction) |
| Models | HOG + colour-histogram features → StandardScaler → PCA (50 components, fitted on train only) → Logistic Regression and SVM (rbf) |
| Split | 80/20 stratified, seed 42 → train 790 (396/394), test 198 (99/99) |
| Features | HOG on 64x64 grayscale (9 orientations, 16x16 cells, 324 features) + 16-bin colour histograms × 3 channels (48 features) = 372 features |
---
## 2. Dataset
| Item | Detail |
|---|---|
| Local copy in this repo | `data/Parasitized/` (495 images) and `data/Uninfected/` (493 images) — the subsample only, 14 MB |
| Full dataset | 27,559 images, 675 MB zip (downloaded once as a single file; only the subsample was kept, the rest deleted) |
| Rows | **988 images** |
| Target | `label`: **Parasitized (495, 50.1%)**, **Uninfected (493, 49.9%)** |
| Duplicated filenames | 0 in the subsample (12 requested files were lost to duplicate basenames across the archive's two copies — see Section 1) |
| Unreadable images | 0 |
| Train / test split | 80/20 stratified, seed 42 → train **790**, test **198** (test: 99 Parasitized, 99 Uninfected) |
| Image size | Varied on disk (roughly 100–150 px); resized to 64x64 RGB for feature extraction |
| Pixel value range | 0–255 |
---
## 3. EDA summary — 30 cells
The notebook contains **exactly 30 EDA code cells**, each as a code cell only (no markdown heading — the notebook has 0 markdown cells). Each EDA code cell starts with a short `print("EDA N")` line so the numbering is visible from the code alone. Every cell produces a real output (table or chart). All EDA cells work on a copy of the data, so they cannot change the training data or the results.
| # | EDA cell | What it shows | Key finding |
|---|---|---|---|
| 1 | Image list shape and columns | Shape, columns, dtypes | 988 images; feature matrix 988 × 372 |
| 2 | First 10 images | File table head | Mixed Parasitized and Uninfected files, ~12 KB each |
| 3 | Last 10 images | File table tail | Nothing unusual at the end of the list |
| 4 | File-size and feature statistics | `describe()` | Mean file size 11.8 KB; HOG features in 0–0.5 |
| 5 | Target balance | Counts, % and pie chart | 495 Parasitized (50.1%) vs 493 Uninfected (49.9%) |
| 6 | Missing values | Missing paths/labels, unreadable images | 0 missing, 0 unreadable |
| 7 | Duplicates | Duplicated filepaths/filenames | 0 duplicates in the subsample |
| 8 | Sample images | 12-image montage | Purple-stained blood-smear cells; parasitized cells show a dark dot |
| 9 | Mean image by class | Mean image per class | Parasitized mean image is darker and more purple in the centre |
| 10 | Std image by class | Std image per class | Variation is concentrated in the cell centre for both classes |
| 11 | Channel means by class | Mean R/G/B per class | Green differs most: Parasitized 104.1 vs Uninfected 113.6; Blue 112.7 vs 120.4; Red nearly equal |
| 12 | Brightness by class | Distributions + table | Parasitized mean 116.92 vs Uninfected 123.09 — parasitized cells are darker |
| 13 | Red channel histogram | Histograms by class | Red distributions overlap heavily |
| 14 | Green channel histogram | Histograms by class | Green shifts darker for Parasitized |
| 15 | Blue channel histogram | Histograms by class | Blue shifts darker for Parasitized |
| 16 | Image dimensions | Resized shape, pixel range | All resized to 64x64 RGB; pixels 0–255 |
| 17 | File size by class | Distributions + table | Parasitized mean 12.6 KB vs Uninfected 11.0 KB |
| 18 | HOG feature statistics | `describe()` of 324 HOG features | HOG values 0–0.5, mostly near 0 |
| 19 | Colour histogram statistics | `describe()` of 48 histogram features | Histogram densities peak in mid bins |
| 20 | PCA variance | Cumulative explained variance | PC1 9.8%, first 5 components 28.9%, first 50 components 74.8% |
| 21 | PCA scatter | First 2 components by class | Two heavily overlapping clouds; PC1/PC2 alone do not separate the classes |
| 22 | Mean HOG vector by class | Line chart | Mean HOG curves are close, with small differences at several indices |
| 23 | Mean colour histogram by class | Line charts per channel | Green and blue histograms shift darker for Parasitized |
| 24 | Brightness vs contrast | Scatter by class | Parasitized cluster sits darker and slightly lower-contrast |
| 25 | Feature correlation with label | Top 15 ranked | hist_ch1_bin3 (0.369), hog_295 (0.310), hog_268 (0.308) — colour and texture both contribute, weakly |
| 26 | Split counts | Train/test counts | Train 790 (396/394), test 198 (99/99) |
| 27 | Brightness percentiles | Quantiles by class | Medians: Parasitized 118.8 vs Uninfected 124.6 |
| 28 | Edge density by class | Mean gradient magnitude | Parasitized mean 10.55 vs Uninfected 9.80 — parasitized cells have slightly more edge content |
| 29 | Saturation and value by class | HSV statistics | Saturation Parasitized 0.185 vs Uninfected 0.146; value ~0.54 both |
| 30 | Dataset overview | Summary table | 988 images, 372 features, mean brightness 120.00, mean file size 11.8 KB |
**Main EDA conclusions:** unlike the retinopathy data, colour does carry signal here — parasitized cells are darker (brightness 116.9 vs 123.1) with lower green/blue means and higher saturation (0.185 vs 0.146), which matches the purple stain of the parasite. But the single-feature correlations are weak (best 0.37), the PCA clouds overlap heavily, and no single feature separates the classes — which is why the verified accuracy (0.7778) is far below the CNN baseline's figure.
---
## 4. Models
| Step | Settings (small verified run) |
|---|---|
| Images | Resized to 64x64 RGB on load |
| Features | HOG (grayscale, 9 orientations, 16x16 pixels per cell, 2x2 cells per block) + 16-bin colour histograms per channel |
| Scaling | `StandardScaler` fitted on the training set |
| Dimensionality | `PCA(n_components=50, random_state=42)` fitted on the training set only (50 components explain 74.8% of the variance) |
| Logistic Regression | `LogisticRegression(max_iter=1000, random_state=42)` on the 50 PCA components |
| SVM | `SVC(kernel="rbf", random_state=42)` on the 50 PCA components |
| Split | 80/20 stratified, `random_state=42` → train 790, test 198 |
| Deep learning | Not run — no GPU here. The baseline's CNN is not part of this run. |
---
## 5. Results accuracy
"Verified" column is what this project measured by running the code on the 988-image subsample (test set n=198, seed 42). **The best verified test accuracy is 0.7778 (SVM rbf, 154/198).** The majority-class dummy baseline is 0.5000 (the subsample is balanced).
| Model | Test accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **SVM (rbf)** | **0.7778** | 0.7819 | 0.7778 | 0.7770 | 0.8652 |
| Logistic Regression | 0.7727 | 0.7728 | 0.7727 | 0.7727 | 0.8408 |
Full table: `outputs/tables/model_comparison.csv`.
Per-class results, SVM rbf (test set, n=198):
| Class | Precision | Recall | F1 | Support |
|---|---|---|---|---|
| Uninfected | 0.8161 | 0.7172 | 0.7634 | 99 |
| Parasitized | 0.7477 | 0.8384 | 0.7905 | 99 |
Full table: `outputs/tables/classification_report.csv`.
The two models are nearly tied (0.7778 vs 0.7727). The SVM catches more parasites (recall 0.8384) but at the cost of more false alarms: 28 uninfected cells are called parasitized, against 16 parasitized cells missed. These numbers are for the 988-image subsample with handcrafted features — they are not the baseline's CNN numbers and are not presented as such.
---
## 6. Model validation
### 6.1 5-fold cross-validation (on the training set)
`StratifiedKFold(n_splits=5, shuffle=True, random_state=42)`, `cross_val_score` on the training set (n=790), full pipeline (scaler + PCA + model) refit per fold. Full table: `outputs/tables/cv_table.csv`.
| Fold | 1 | 2 | 3 | 4 | 5 |
|---|---|---|---|---|---|
| LogReg accuracy | 0.8165 | 0.7278 | 0.7658 | 0.7848 | 0.7911 |
| SVM accuracy | 0.7785 | 0.7532 | 0.8228 | 0.7785 | 0.8101 |
**LogReg mean 0.7772, std 0.0295. SVM mean 0.7886, std 0.0249.** The CV means match the test accuracies (0.7727 and 0.7778) closely, so the test numbers are not a lucky split — but the fold scores swing by up to 9 points, which reflects how hard this subsample is.
### 6.2 Confusion matrix (SVM rbf, test set, n=198; rows = true, columns = predicted)
| | Predicted Uninfected | Predicted Parasitized |
|---|---|---|
| **True Uninfected** | **71** | 28 |
| **True Parasitized** | 16 | **83** |
Chart: `outputs/figures/confusion_matrix_svm_rbf.png`.
The model over-calls parasitized: 28 false alarms against 16 misses. For a screening use, catching parasites (recall 0.8384) matters more than the false alarms.
### 6.3 ROC-AUC
| Model | ROC-AUC |
|---|---|
| SVM (rbf) | **0.8652** |
| Logistic Regression | 0.8408 |
Chart: `outputs/figures/roc_curve.png`. Both models rank cells above chance (0.5), but well below the near-perfect ranking a CNN achieves on the full data.
### 6.4 Classification report (test set)
Full table: `outputs/tables/classification_report.csv` (see Section 5 for the per-class numbers). Macro-average precision/recall/F1 for the SVM are 0.7819/0.7778/0.7770.
### 6.5 Most correlated features
Full table: `outputs/tables/eda25_feature_target_corr.csv`.
Chart: `outputs/figures/eda25_feature_target_corr.png`.
| Rank | Feature | Correlation with label |
|---|---|---|
| 1 | hist_ch1_bin3 (green histogram) | 0.369 |
| 2 | hog_295 | 0.310 |
| 3 | hog_268 | 0.308 |
| 4 | hog_205 | 0.303 |
| 5 | hist_ch1_bin2 (green histogram) | 0.298 |
The strongest signals are split between colour (green histogram bins) and texture (HOG), and all are weak (≤0.37) — no single feature is decisive.
### 6.6 Learning curve (SVM rbf, accuracy, 3-fold)
Full table: `outputs/tables/learning_curve.csv`.
Chart: `outputs/figures/learning_curve.png`.
| Training examples | Training accuracy | Validation accuracy |
|---|---|---|
| 105 | 0.9651 | 0.7646 |
| 245 | 0.9320 | 0.7785 |
| 385 | 0.9342 | 0.7836 |
| 526 | 0.9322 | 0.7772 |
Validation accuracy is flat (0.7646 → 0.7772) as data grows while training accuracy stays near 0.93 — the model is overfitting the handcrafted features, and more images of the same kind would not lift it much. A learned representation is what this task needs.
---
## 7. Graphs and tables
All files are generated by running the notebook. Figures are PNG (120 dpi); tables are CSV.
### Figures — `outputs/figures/` (24 files)
| File | Content |
|---|---|
| `eda05_target_balance.png` | Label pie chart (495 vs 493) |
| `eda08_sample_images.png` | 12-image sample montage |
| `eda09_mean_image_by_class.png` | Mean image per class |
| `eda10_std_image_by_class.png` | Std image per class |
| `eda11_channel_means.png` | Mean channel values by class |
| `eda12_brightness.png` | Brightness distribution by class |
| `eda13_red_hist.png` | Red channel histogram by class |
| `eda14_green_hist.png` | Green channel histogram by class |
| `eda15_blue_hist.png` | Blue channel histogram by class |
| `eda17_file_size.png` | File size (KB) by class |
| `eda20_pca_variance.png` | PCA cumulative explained variance |
| `eda21_pca_scatter.png` | PCA scatter (first 2 components) |
| `eda22_mean_hog.png` | Mean HOG vector by class |
| `eda23_mean_colour_hist.png` | Mean colour histogram by class |
| `eda24_brightness_vs_contrast.png` | Brightness vs contrast by class |
| `eda25_feature_target_corr.png` | Top 15 features by correlation with label |
| `eda27_brightness_box.png` | Brightness boxplot by class |
| `eda28_edge_density.png` | Edge density by class |
| `eda29_hsv.png` | Saturation and value by class |
| `eda30_final_counts.png` | Final image counts by class |
| `confusion_matrix_logistic_regression.png` | Confusion matrix, Logistic Regression (test set, n=198) |
| `confusion_matrix_svm_rbf.png` | Confusion matrix, SVM rbf (test set, n=198) |
| `roc_curve.png` | ROC curves, both models |
| `learning_curve.png` | Learning curve, SVM rbf (accuracy) |
### Tables — `outputs/tables/` (25 files)
| File | Content |
|---|---|
| `dataset_summary.csv` | File-size statistics |
| `target_distribution.csv` | Label counts and percentages |
| `missing_zero_counts.csv` | Missing paths/labels, unreadable images |
| `eda01_file_list.csv` | Image file list (path, label, size) |
| `eda07_duplicates.csv` | Duplicated filepaths/filenames |
| `eda11_channel_means.csv` | Mean R/G/B per class |
| `eda12_brightness_by_class.csv` | Brightness statistics by class |
| `eda16_image_dimensions.csv` | Resized dimensions and pixel range |
| `eda17_file_size_by_class.csv` | File-size statistics by class |
| `eda18_hog_stats.csv` | HOG feature statistics |
| `eda19_colour_hist_stats.csv` | Colour-histogram feature statistics |
| `eda20_pca_variance.csv` | PCA explained variance per component |
| `eda25_feature_target_corr.csv` | Top 15 features by correlation with label |
| `eda26_split_counts.csv` | Train/test counts |
| `eda27_brightness_percentiles.csv` | Brightness quantiles by class |
| `eda28_edge_density.csv` | Edge-density statistics by class |
| `eda29_hsv_stats.csv` | Saturation/value statistics by class |
| `eda30_dataset_overview.csv` | Dataset overview |
| `model_comparison.csv` | Accuracy, precision, recall, F1, ROC-AUC — both models |
| `cv_table.csv` | 5-fold CV accuracy per fold (train set) |
| `classification_report.csv` | Precision, recall, F1 per class (SVM) |
| `learning_curve.csv` | Training / validation accuracy by training-set size |
| `roc_auc.csv` | ROC-AUC per model |
| `confusion_matrix.csv` | Confusion matrix counts (SVM) |
| `dummy_baseline.csv` | Majority-class dummy accuracy |
### Other files in this folder
| File | Content |
|---|---|
| `malaria-detection-99-7.ipynb` | **The new notebook** — 42 code cells, 0 markdown cells, executed, no errors |
| `data/Parasitized/` | 495 Parasitized images (subsample) |
| `data/Uninfected/` | 493 Uninfected images (subsample) |
| `REPORT.md` | This report |
| `README.md` | Short README with how to run and the results table |
---
## 8. Limitations
1. **Small subsample.** Only 988 of the 27,559 images are used (495/493 per class). The test set has 198 images, so one image is worth 0.5 points, and the 5-fold CV means (LogReg 0.7772, SVM 0.7886) are the more stable estimates.
2. **Handcrafted features, not deep learning.** HOG + colour histograms cannot match a CNN on the full dataset. The 0.7778 here is a small-run number, not the baseline's number.
3. **Twelve images lost.** The archive contains each image twice under different folders with the same filename, so 12 of the 1,000 requested images overwrote each other on extraction; the subsample is 988, not 1,000.
4. **Single 80/20 split.** All headline numbers come from one stratified split (seed 42). The CV fold scores swing from 0.7278 to 0.8228, so the exact test number depends on the split.
5. **No clinical use.** This is a learning / portfolio notebook. It must not be used to diagnose malaria.
6. **Preprocessing.** Images are resized to 64x64 for features; the small dark parasite dot loses detail at that size, which likely costs accuracy.
---
## 9. How to run
```bash
# 1. Go to this folder
cd 34-malaria-detection-99-7
# 2. Use the project Python environment (scikit-image, pandas, matplotlib, seaborn, nbconvert)
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
malaria-detection-99-7.ipynb \
--output malaria-detection-99-7.ipynb \
--ExecutePreprocessor.timeout=1800
```
The notebook reads the images in `data/Parasitized/` and `data/Uninfected/` (shipped in this folder). Running it regenerates all files under `outputs/figures/` and `outputs/tables/`. Runtime is about 8 minutes on a shared VM (HOG extraction on 988 images is the slowest part).
---
