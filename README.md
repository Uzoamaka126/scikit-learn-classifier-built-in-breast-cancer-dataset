# Breast Cancer Classifier (scikit-learn)

A small, reproducible classification example using scikit-learn's built-in Wisconsin Diagnostic Breast Cancer dataset. The project is intended for learning about a basic classification workflow: inspect the data, split it into training and test sets, fit a model, and report held-out metrics.

This dataset is bundled with scikit-learn, so running the example does not require downloading patient data. It is a teaching example, not a clinical tool and not an analysis of GDC data.

## Setup

Requires Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install scikit-learn pandas matplotlib
```

`pandas` and `matplotlib` are for tabular inspection and optional plots; the classifier can be built with scikit-learn alone.

## Run

Run the classifier from the repository root:

```bash
python src/classifier.py
```

The script loads the built-in dataset, makes a stratified train/test split with a fixed random seed, tunes logistic regression regularization with five-fold cross-validation on the training split, then evaluates the selected pipeline once on the held-out test split. It selects using malignant-class recall and prints that cross-validation score, the selected setting, and held-out evaluation metrics. No external data files are needed.

## Suggested workflow

1. Inspect the sample count, feature count, class labels, and class balance.
2. Split the data with stratification and a fixed seed.
3. Keep scaling inside a scikit-learn `Pipeline` so it is fit separately within each training fold.
4. Select logistic regression regularization using five-fold cross-validation on the training split, with malignant recall as the selection metric.
5. Evaluate the selected pipeline once on the held-out test set and report accuracy, precision, recall, F1, and a confusion matrix.

## Leakage note for GDC case data

The built-in dataset has one row per case, but GDC data can include multiple samples, aliquots, or files from the same case. If those records are split randomly by row, related data from one patient can land in both training and test sets, making evaluation look better than performance on genuinely unseen patients. Group the split by case or patient identifier so all records from a case stay together.

Leakage can also enter through features that reveal the label or include information collected after diagnosis, and through preprocessing or feature selection performed on the full dataset before splitting. Fit learned preprocessing and selection only on each training split, ideally by keeping those steps inside a pipeline. If the goal is performance on a new cohort or institution, reserve a cohort- or site-based holdout when the data supports it.
