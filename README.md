# Malaria Cell Detection — Small Verified Run
An ML notebook, with a full 30-cell EDA,
model training and validation.
The baseline is a convolutional neural network on the full 27,559-image dataset, which needs a GPU. This run uses the documented small verified run instead: handcrafted features (HOG + colour histograms) + PCA + Logistic Regression / SVM on a stratified subsample of 988 images (495 Parasitized, 493 Uninfected). Everything reported here is measured on that subsample.
- **Dataset:** Malaria Cell Images Dataset — 27,559 images; subsample here is 495 Parasitized + 493 Uninfected
- **Notebook:** `malaria-detection-99-7.ipynb` (42 code cells, 0 markdown cells, executed, no errors)
- **Full report:** `REPORT.md`
## Results (verified, test set n=198, seed 42)
| Model | Accuracy | Precision (macro) | Recall (macro) | F1 (macro) | ROC-AUC |
|---|---|---|---|---|---|
| **SVM (rbf)** | **0.7778** | 0.7819 | 0.7778 | 0.7770 | 0.8652 |
| Logistic Regression | 0.7727 | 0.7728 | 0.7727 | 0.7727 | 0.8408 |
Per class (SVM): Uninfected: precision 0.8161, recall 0.7172, F1 0.7634; Parasitized: 0.7477 / 0.8384 / 0.7905. Confusion matrix (test, n=198): [[71, 28], [16, 83]].
5-fold CV on the training set: SVM mean **0.7886**, std 0.0249; Logistic Regression mean **0.7772**, std 0.0295. Majority-class dummy baseline: 0.5000. Strongest features by correlation with the label: green histogram bin 3 (0.369), hog_295 (0.310), hog_268 (0.308).
## Graphs
![Target balance](outputs/figures/eda05_target_balance.png)
![Sample images](outputs/figures/eda08_sample_images.png)
![PCA scatter](outputs/figures/eda21_pca_scatter.png)
![Confusion matrix](outputs/figures/confusion_matrix_svm_rbf.png)
![ROC curve](outputs/figures/roc_curve.png)
![Learning curve](outputs/figures/learning_curve.png)
## What's inside
- `malaria-detection-99-7.ipynb` — clean notebook: 42 code cells only (0 markdown cells), 30 EDA code cells (EDA 1–EDA 30), HOG + colour-histogram features, PCA, Logistic Regression and SVM, validation (CV, confusion matrix, ROC, classification report, learning curve)
- `data/Parasitized/` — 495 Parasitized images (subsample)
- `data/Uninfected/` — 493 Uninfected images (subsample)
- `outputs/figures/` — 24 PNG charts
- `outputs/tables/` — 25 CSV tables (model comparison, CV, classification report, dataset summary, …)
## How to run
```bash
cd 34-malaria-detection-99-7
~/workspace/venv_nb/bin/python -m nbconvert --to notebook --execute \
malaria-detection-99-7.ipynb \
--output malaria-detection-99-7.ipynb \
--ExecutePreprocessor.timeout=1800
```
Runs in about 8 minutes and regenerates `outputs/figures/` and `outputs/tables/`.
