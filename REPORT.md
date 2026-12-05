# Malaria Detection from Cell Images — Classical Machine Learning on HOG + Colour Features

## 1. Title

**Malaria Detection from Cell Images — Classical Machine Learning on HOG + Colour Features**

Binary classification of thin blood-smear cell images as Uninfected (class 0) or Parasitized (class 1), using handcrafted image features and five classical machine-learning models. Best verified test accuracy: **0.7929** (Random Forest and XGBoost tie).

> Honest-number note: the repository name carries "99-7", but no measured number in this project supports 99.7%. The verified test accuracy on the held-out test set is **0.7929** (157 of 198 correct). Every number in this report comes from the executed notebook's stored outputs and `results_summary.csv`.

## 2. Abstract

This project classifies malaria-infected red blood cells from cell images using only classical machine learning — no deep neural network. Each image is resized to 64×64 and turned into 381 handcrafted features: 324 Histogram of Oriented Gradients (HOG) features, 48 RGB colour-histogram bins, and 9 colour/brightness statistics. The 988-image sample is split 80/20 (790 train, 198 test, stratified, `random_state=42`), standardised, and reduced to 50 principal components that keep 76.25% of the variance. Five models are compared: Logistic Regression, SVM (rbf), Random Forest, KNN (k=5), and XGBoost.

Random Forest and XGBoost tie for the best test accuracy at **0.7929**. Random Forest is the notebook's designated best model (it wins the tie on the stable sort) and is the only model with a measured cross-validation score: **5-fold CV mean 0.7873** (std 0.0168), close to its test score of 0.7929. The model is strong at spotting parasitized cells (recall 0.8586) but weaker on uninfected cells (recall 0.7273; 27 of 99 uninfected cells misclassified). Training accuracy is 1.0000 against a test accuracy of 0.7929, a gap of 0.2071, so the notebook's own rule labels the fit **overfitting**. The measured ceiling for this handcrafted-feature pipeline on this sample is about **79%** — well below 95% — and the final three-sample prediction demo gets **2 of 3 correct**.

## 3. Gap

The gap this project measures is the limit of handcrafted features on small, downscaled cell images:

- **Weak single-feature signal.** The single most label-correlated feature, HOG feature f343, correlates only **0.369** with the label. The strongest colour signal, green-channel mean, correlates **−0.319**. No single feature separates the classes.
- **Information lost in compression.** Images are downscaled to 64×64 and then reduced by PCA to 50 components that retain only **76.25%** of the variance; the first 10 components together explain only **41.73%**. Fine parasite texture that a human microscopist would see is compressed away before any model sees it.
- **Memorisation instead of generalisation.** Random Forest reaches **1.0000** training accuracy but only **0.7929** on unseen test images — a gap of **0.2071**. The model memorises the 790 training images rather than learning a rule that transfers.
- **One class is much harder.** Uninfected cells are misclassified at **0.2727** (27 of 99), almost double the parasitized error rate of **0.1414** (14 of 99). The pipeline is biased toward calling cells parasitized: 27 false alarms against 14 missed infections.
- **Small sample.** Only **988** images support the whole experiment, so every estimate carries wide uncertainty — the 5-fold CV scores swing from 0.7658 to 0.8165.

The gap is therefore concrete and measured: on 988 downscaled images with handcrafted features, classical models plateau near 79% and overfit, with uninfected cells as the weak spot.

## 4. Innovation

What this project contributes, within the limits above:

- **A compact classical baseline, fully measured.** Instead of a deep network, the project tests whether HOG shape features plus colour histograms are enough for malaria cell classification — and answers it with numbers: they are enough for ~79%, and no further. That measured ceiling is the finding.
- **A like-for-like comparison of five models on identical features.** Logistic Regression, SVM (rbf), Random Forest, KNN (k=5), and XGBoost all train on the same 50 PCA components, so the ranking (tree ensembles on top, KNN last at 0.7172) is a fair model comparison rather than a feature comparison.
- **An honest tie, reported as a tie.** Random Forest and XGBoost both score **0.7929** test accuracy. The report does not crown one by rounding or by cherry-picking a metric: Random Forest leads on precision (0.7981 vs 0.7954) and ROC AUC (0.8611 vs 0.8438), XGBoost leads marginally on F1 (0.7925 vs 0.7920), and only Random Forest has a measured CV score (0.7873).
- **Error analysis by class.** The report shows exactly where the model fails — uninfected cells at 27.27% error — which points the next iteration at the real problem (false alarms) instead of at overall accuracy.
- **Reproducible, dependency-light pipeline.** The whole experiment is 34 code cells with fixed seeds (`random_state=42`) and a stratified split, so the numbers can be re-run and checked exactly.

## 5. Methodology

1. **Feature extraction (cached).** Each cell image is resized to 64×64 RGB. From the resized image the pipeline computes: HOG features on the grayscale image (9 orientations, 16×16 pixels per cell, 2×2 cells per block → 324 features), a 16-bin density histogram for each RGB channel (48 features), and 9 statistics (per-channel mean and standard deviation, grayscale mean and standard deviation, mean HSV saturation). Total: **381 features** per image. The extracted feature table is cached and loaded by the notebook; the notebook does not re-extract features.
2. **Exploratory checks.** Shape (988 rows × 382 columns including the label), dtypes, missing values (0), exact duplicates (0), descriptive statistics, class balance, per-class image statistics, sample-image display (8 images), brightness/saturation histograms and boxplots by class, and label correlations for every feature.
3. **Cleaning.** Duplicate-row removal (0 rows removed — the data was already clean) and a class-balance check: 493 Uninfected, 495 Parasitized (majority-class baseline accuracy 0.501).
4. **Split and scaling.** Stratified 80/20 split (`test_size=0.2`, `random_state=42`): 790 train, 198 test; train positive share 0.5013, test positive share 0.5000. Features are standardised with `StandardScaler` (fit on train only) and reduced with PCA to **50 components** (explained variance 0.7625).
5. **Model training.** Five models train on the 50 PCA components: Logistic Regression (`max_iter=1000`), SVM with rbf kernel (`probability=True`), Random Forest (300 trees), KNN (k=5), XGBoost (`eval_metric="logloss"`). All use `random_state=42` where applicable. Each model is scored on the test set with accuracy, macro precision, macro recall, macro F1, and ROC AUC.
6. **Model selection.** Models are ranked by test accuracy. The top model is re-scored with 5-fold stratified cross-validation (shuffle, `random_state=42`).
7. **Diagnosis.** Confusion matrix and per-class classification report for the best model, train-vs-test accuracy gap with an over/underfit verdict, a majority-class dummy baseline, a learning curve for Logistic Regression (3-fold, 5 training sizes), per-class error rates, and a final 3-sample prediction demo.

## 6. Dataset

| Item | Value |
|---|---|
| Images | 988 cell images |
| Classes | Uninfected (0): 493 images; Parasitized (1): 495 images |
| Class balance | 49.9% / 50.1% — effectively balanced |
| Majority-class baseline accuracy | 0.501 |
| Features per image | 381 (324 HOG + 48 RGB histogram + 9 colour/brightness statistics) |
| Image size used | 64×64 RGB (resized before feature extraction) |
| Missing values | 0 cells |
| Exact duplicate rows | 0 (0 before and after cleaning) |
| Near-zero-variance features | 26 of 381 (std under 0.001) |
| Feature std range | 0.0000 to 16.6902 |
| Train / test split | 790 / 198 (stratified 80/20, random_state=42) |
| Train positive share | 0.5013 |
| Test positive share | 0.5000 |

Per-class image statistics (means): uninfected cells are brighter and less saturated than parasitized cells — grayscale mean 120.863 vs 114.023, saturation mean 0.146 vs 0.185, green-channel mean 113.601 vs 104.114. These are small shifts with wide overlap, which is why no single colour statistic separates the classes (strongest colour correlation with the label is green mean at −0.319; saturation at 0.258).

Top 12 features by absolute correlation with the label: f343 (0.369), g_mean (−0.319), f268 (0.314), f295 (0.306), f205 (0.306), f266 (0.302), f342 (0.298), f93 (0.296), f228 (0.295), f122 (0.294), f344 (0.293), f32 (0.293).

## 7. Results

All numbers below are from the executed notebook's stored outputs and `results_summary.csv`, rounded to 4 decimal places.

### 7.1 Model comparison (test set, n = 198)

| Model | Test accuracy | Precision | Recall | F1 | ROC AUC | CV score |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | 0.7929 | 0.7981 | 0.7929 | 0.7920 | 0.8611 | 0.7873 |
| XGBoost | 0.7929 | 0.7954 | 0.7929 | 0.7925 | 0.8438 | — |
| Logistic Regression | 0.7778 | 0.7788 | 0.7778 | 0.7776 | 0.8536 | — |
| SVM rbf | 0.7778 | 0.7819 | 0.7778 | 0.7770 | 0.8751 | — |
| KNN k=5 | 0.7172 | 0.7246 | 0.7172 | 0.7148 | 0.8088 | — |

CV was measured only for the best model (Random Forest); the other four models have no CV score in `results_summary.csv`. Note that 0.8438 for XGBoost is its **ROC AUC**, not a cross-validation score.

![Test accuracy by model](figures/model_test_accuracy.png)

![ROC AUC by model](figures/roc_auc.png)

### 7.2 Best model: Random Forest — per-class results (test n = 198, 157 correct)

| Class | Precision | Recall | F1-score | Support |
|---|---:|---:|---:|---:|
| 0 — Uninfected | 0.8372 | 0.7273 | 0.7784 | 99 |
| 1 — Parasitized | 0.7589 | 0.8586 | 0.8057 | 99 |
| Accuracy | | | 0.7929 | 198 |
| Macro avg | 0.7981 | 0.7929 | 0.7920 | 198 |
| Weighted avg | 0.7981 | 0.7929 | 0.7920 | 198 |

### 7.3 Confusion matrix (Random Forest, rows true, columns predicted)

| | Predicted 0 | Predicted 1 |
|---|---|---:|
| True 0 — Uninfected | 72 | 27 |
| True 1 — Parasitized | 14 | 85 |

![Confusion matrix](figures/confusion_matrix.png)

### 7.4 Errors by class

| Class | n | Wrong | Error rate |
|---|---|---:|---:|
| 0 — Uninfected | 99 | 27 | 0.2727 |
| 1 — Parasitized | 99 | 14 | 0.1414 |

### 7.5 Feature importance (Random Forest, top 15 PCA components)

| Component | Importance |
|---|---:|
| PC1 | 0.1327 |
| PC6 | 0.0693 |
| PC4 | 0.0575 |
| PC3 | 0.0335 |
| PC12 | 0.0260 |
| PC17 | 0.0233 |
| PC29 | 0.0213 |
| PC31 | 0.0202 |
| PC27 | 0.0195 |
| PC13 | 0.0192 |
| PC37 | 0.0186 |
| PC5 | 0.0181 |
| PC19 | 0.0180 |
| PC14 | 0.0178 |
| PC2 | 0.0177 |

PC1 alone carries more than twice the importance of the next component, but the importance is spread thinly across many components — no small set of components dominates, which matches the weak single-feature correlations in Section 6.

### 7.6 What the numbers mean

- The best test accuracy, **0.7929**, beats the majority-class baseline (**0.501**) by 0.2919 and the dummy classifier's test accuracy (**0.5000**) by 0.2929. The models learn real signal — but only up to ~79%.
- SVM (rbf) has the highest ROC AUC (**0.8751**) despite tying Logistic Regression on accuracy (0.7778), so it ranks the two classes better than its hard predictions suggest.
- KNN is clearly the weakest model (0.7172), 0.0757 behind the leaders.
- The tie at the top is exact: both Random Forest and XGBoost get 157 of 198 test images right.

## 8. Validation

### 8.1 Cross-validation (Random Forest, 5-fold stratified, train n = 790)

| Fold | Accuracy |
|---:|---:|
| 1 | 0.7785 |
| 2 | 0.7848 |
| 3 | 0.7911 |
| 4 | 0.7658 |
| 5 | 0.8165 |
| **Mean** | **0.7873** |
| **Std** | **0.0168** |

![Random Forest 5-fold CV](figures/cv_folds.png)

CV mean (0.7873) sits 0.0056 below the test accuracy (0.7929). The two estimates agree: the model's true accuracy on new images from this sample is around 0.79, and the fold spread (0.7658–0.8165) shows how much that estimate moves with only 790 training images.

### 8.2 Train/test gap and over/underfit verdict

| Measure | Value |
|---|---|
| Best model | Random Forest |
| Train accuracy | 1.0000 |
| Test accuracy | 0.7929 |
| Train minus test gap | 0.2071 |
| Verdict (notebook rule: gap > 0.10 = overfitting) | **Overfitting** |

Random Forest memorises the training set perfectly (1.0000) and loses 0.2071 on unseen images. The fit is overfitting, not balanced and not underfitting. The CV result supports the same reading: CV (0.7873) is far below train accuracy (1.0000).

### 8.3 Learning curve (Logistic Regression, 3-fold)

| Training size | Mean train accuracy | Mean validation accuracy |
|---:|---:|---:|
| 105 | 0.9905 | 0.7216 |
| 210 | 0.8635 | 0.7355 |
| 315 | 0.8529 | 0.7633 |
| 420 | 0.8452 | 0.7785 |
| 526 | 0.8435 | 0.7912 |

Validation accuracy is still climbing at the largest training size (0.7912 and rising), while train accuracy settles near 0.8435. More training images would likely help a little, but the curve is flattening — the remaining error looks like a feature limit, not a data-size limit.

### 8.4 Baseline check

| Model | Test accuracy |
|---|---|
| Majority-class dummy | 0.5000 |
| Best model (Random Forest) | 0.7929 |

The best model beats the dummy by 0.2929, so the result is a genuine learned signal, not a class-balance artefact.

### 8.5 Validation verdict

The 0.7929 test accuracy is a trustworthy estimate for this pipeline on this sample: CV (0.7873) and test (0.7929) agree, the split was stratified, and the dummy baseline is far below. But the headline comes with a warning — the best model overfits (train 1.0000 vs test 0.7929), so its test score should be read as the ceiling of this handcrafted-feature setup, not as a model that has learned the underlying rule.

## 9. Final Prediction Demo + Verdict

The notebook's last cell predicts the first three test samples with the best model (Random Forest):

| Sample | Predicted | True | Result |
|---:|---:|---:|---|
| 0 | 0 | 1 | WRONG |
| 1 | 1 | 1 | CORRECT |
| 2 | 0 | 0 | CORRECT |

**Correct: 2 of 3.**

The single miss is the exact failure mode the full test set shows: sample 0 is a parasitized cell (true 1) predicted as uninfected — a missed infection, the rarer error type (14 of 99 parasitized cells). On only three samples this demo proves nothing on its own; it is consistent with the full-set result (157 of 198 correct, 0.7929) rather than evidence for it.

**Overall verdict:** the pipeline works and is honestly measured — ~79% test accuracy, CV-confirmed, clearly above baseline — but it is a below-95% ceiling topic. The repo name's "99-7" is not supported by any measured number and must not be quoted as a result. The model overfits, misses uninfected-cell errors at 27.27%, and needs better features (or full-resolution images, or a convolutional model) to move past ~79%.

## 10. Future Plan

1. **Fix the overfit first.** Limit tree depth, require a minimum samples per leaf, or prune the Random Forest; re-check the train/test gap — the target is a gap under 0.10 while holding test accuracy at or above 0.7929.
2. **Use the full-resolution images.** Features here come from 64×64 downscaled images. Extract HOG and colour features at the native resolution, and test whether the extra texture moves accuracy past 0.79.
3. **Attack the uninfected-cell errors.** 27 of 99 uninfected cells are called parasitized (0.2727 error). Try class-weighted training, a tuned decision threshold on predicted probabilities, or targeted augmentation of uninfected cells.
4. **Measure CV for every model, not just the best.** The current CV column is empty for four of five models; a 5-fold CV per model would make the ranking (especially the Random Forest / XGBoost tie) statistically grounded instead of decided by a single 198-image test split.
5. **Add a convolutional baseline.** Train a small CNN on the raw images and compare it against the 0.7929 handcrafted ceiling on the same split — the gap between the two is the value of learned features over HOG + colour.
6. **Grow the sample.** The learning curve is still rising at 526 training images, so more labelled cell images should add a few points — but only after the feature limit in step 2 is addressed.
7. **Tune the decision threshold.** With parasitized recall at 0.8586 and uninfected recall at 0.7273, a threshold sweep on ROC operating points could trade a few false alarms for fewer missed infections, which matters more in a screening use case.

## 11. References

- Feature method: Histogram of Oriented Gradients (HOG) for shape, per-channel RGB histograms for colour, and per-channel mean/standard-deviation plus grayscale statistics and mean HSV saturation — implemented with scikit-image (`skimage.feature.hog`, `skimage.color.rgb2hsv`) and Pillow, as coded in the notebook.
- Dimensionality reduction and modelling: scikit-learn — `StandardScaler`, `PCA` (50 components), `LogisticRegression`, `SVC` (rbf kernel), `RandomForestClassifier` (300 trees), `KNeighborsClassifier` (k=5), `StratifiedKFold`, `cross_val_score`, `learning_curve`, and the classification metrics used throughout.
- Gradient boosting: XGBoost (`XGBClassifier`, `eval_metric="logloss"`).
- Visualisation: Matplotlib and Seaborn (confusion-matrix heatmap, ROC curves, correlation and importance charts).
- Dataset: 988 thin blood-smear cell images in two classes, Uninfected (493) and Parasitized (495), supplied as the project's image folders and summarised in the feature table used by the notebook.

## 12. Reproducibility

- **Notebook:** `34-malaria-detection-99-7-github.ipynb` — 34 code cells, 0 markdown cells, 0 comments, 0 error outputs. Run it top to bottom; the last cell is the 3-sample prediction demo (expected output: 2 of 3 correct).
- **Inputs:** the notebook loads a cached feature table of 988 rows × 382 columns (381 features + label). If the cached table is absent, the notebook falls back to extracting features from the `Uninfected` and `Parasitized` image folders with the same 64×64 HOG + histogram + statistics routine.
- **Fixed seeds:** `random_state=42` for the train/test split, PCA, all seeded models, and the cross-validation shuffle. The split is stratified, so class proportions are preserved (train 0.5013 positive, test 0.5000 positive).
- **Environment:** Python 3 with NumPy, pandas, Matplotlib, Seaborn, Pillow, scikit-image, scikit-learn, and XGBoost.
- **Outputs to check after a re-run:** `results_summary.csv` should show Random Forest and XGBoost tied at test accuracy 0.7929, Random Forest CV mean 0.7873, and the confusion matrix [[72, 27], [14, 85]]; the final cell should print "correct: 2 of 3".
- **Figures:** the four PNGs in `figures/` were drawn from the stored numeric outputs listed in this report (model table, confusion matrix, ROC AUC values, CV fold scores), because the executed notebook stored no image outputs of its own.
