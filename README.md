# Malaria Detection from Cell Images

Binary classification of thin blood-smear cell images as **Uninfected** or **Parasitized**, using handcrafted image features and classical machine learning — no deep neural network.

## Result (verified)

| Model | Test accuracy | Precision | Recall | F1 | ROC AUC | CV score |
|---|---:|---:|---:|---:|---:|---:|
| Random Forest | **0.7929** | 0.7981 | 0.7929 | 0.7920 | 0.8611 | 0.7873 |
| XGBoost | **0.7929** | 0.7954 | 0.7929 | 0.7925 | 0.8438 | — |
| Logistic Regression | 0.7778 | 0.7788 | 0.7778 | 0.7776 | 0.8536 | — |
| SVM rbf | 0.7778 | 0.7819 | 0.7778 | 0.7770 | 0.8751 | — |
| KNN k=5 | 0.7172 | 0.7246 | 0.7172 | 0.7148 | 0.8088 | — |

- **Best test accuracy: 0.7929** (157 of 198 test images correct). Random Forest and XGBoost tie exactly; Random Forest is the notebook's designated best model and the only one with a measured CV score (**5-fold CV mean 0.7873**, std 0.0168). XGBoost's 0.8438 is its ROC AUC, not a CV score.
- **Test set: 198 images** (train 790, stratified 80/20 split, `random_state=42`).
- **Fit verdict: overfitting** — train accuracy 1.0000 vs test 0.7929, a gap of 0.2071.
- **Per-class errors:** uninfected cells 27/99 wrong (0.2727); parasitized cells 14/99 wrong (0.1414).
- **Baseline:** majority-class accuracy 0.501; dummy classifier 0.5000.
- **Final demo:** 2 of 3 sample predictions correct.
- **Ceiling:** this handcrafted-feature pipeline plateaus near 79% on this sample — a below-95% result, stated honestly. The "99-7" in the repository name is not a measured result.

## How it works

1. Each cell image is resized to 64×64 and turned into **381 features**: 324 HOG shape features, 48 RGB colour-histogram bins, and 9 colour/brightness statistics.
2. Features are standardised and reduced with PCA to **50 components** (76.25% of variance kept).
3. Five models train on the same 50 components and are ranked on the held-out test set.
4. The best model is checked with 5-fold cross-validation, a confusion matrix, a train/test gap check, and a 3-sample prediction demo.

## Dataset

- **988 cell images**: 493 Uninfected, 495 Parasitized — effectively balanced.
- 0 missing values, 0 duplicate rows, 26 near-zero-variance features.

![Test accuracy by model](figures/model_test_accuracy.png)

![Confusion matrix — Random Forest](figures/confusion_matrix.png)

![ROC AUC by model](figures/roc_auc.png)

![Random Forest 5-fold CV](figures/cv_folds.png)

## Files

- `34-malaria-detection-99-7-github.ipynb` — the full experiment: 34 code cells, executed, with stored outputs.
- `REPORT.md` — full write-up: gap, innovation, methodology, dataset, results, validation, prediction demo, future plan, references, reproducibility.
- `figures/` — charts drawn from the verified results (model comparison, confusion matrix, ROC AUC, CV folds).

## Reproduce

Run the notebook top to bottom with the cached feature table (988 rows × 382 columns) alongside it. Fixed seeds (`random_state=42`) make the split, PCA, models, and CV deterministic. Expected outputs: Random Forest / XGBoost tie at 0.7929 test accuracy, Random Forest CV mean 0.7873, confusion matrix [[72, 27], [14, 85]], final demo "correct: 2 of 3".
