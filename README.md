# Breast Cancer Classifier (scikit-learn)

A small, reproducible classification example using scikit-learn's built-in Wisconsin Diagnostic Breast Cancer dataset. The project is intended for learning about a basic classification workflow: inspect the data, split it into training and test sets, fit a model, and report held-out metrics.

This dataset is bundled with scikit-learn, so running the example does not require downloading patient data. It is a teaching example, not a clinical tool and not an analysis of GDC data.

## Setup

Requires Python 3.10 or newer. From the repository root, create and activate a virtual environment, then install the dependencies:

```bash
python -m venv .venv
source .venv/bin/activate  # Windows: .venv\Scripts\activate
python -m pip install --upgrade pip
python -m pip install -r requirements.txt
```

The requirements file includes scikit-learn for the classifier and pandas for loading the dataset as a DataFrame.

## Run

Run the classifier from the repository root:

```bash
python src/classifier.py
```

The script loads the built-in dataset, makes a stratified train/test split with a fixed random seed, tunes logistic regression regularization with five-fold cross-validation on the training split, then evaluates the selected pipeline once on the held-out test split. It selects using malignant-class recall and prints that cross-validation score, the selected setting, and held-out evaluation metrics. No external data files are needed.

## Tests

Run the command-line smoke test with Python's built-in `unittest` module:

```bash
python -m unittest discover -s tests -v
```

The test runs the classifier and checks that it exits successfully and prints the dataset summary, model-selection details, and evaluation output.

## Suggested workflow

1. Inspect the sample count, feature count, class labels, and class balance.
2. Split the data with stratification and a fixed seed.
3. Keep scaling inside a scikit-learn `Pipeline` so it is fit separately within each training fold.
4. Select logistic regression regularization using five-fold cross-validation on the training split, with malignant recall as the selection metric.
5. Evaluate the selected pipeline once on the held-out test set and report accuracy, precision, recall, F1, and a confusion matrix.

## How to read the results

The training-only cross-validation section shows how the regularization setting was selected. Its malignant-recall score is the average recall across the training folds for the selected setting. It guides model selection; it is not the final estimate of performance.

The held-out test metrics evaluate the selected model on cases that were not used to fit or select it:

- **Accuracy** is the fraction of test cases classified correctly.
- **Precision** for a class is the fraction of predictions for that class that were correct.
- **Recall** for a class is the fraction of actual cases of that class that the model identified.
- **F1** combines precision and recall into one summary score.
- **Support** is the number of actual test cases in each class.

The confusion matrix is printed with actual classes as rows and predicted classes as columns. With the dataset's class order (`malignant`, then `benign`), the top-left cell is malignant cases correctly predicted malignant, and the top-right cell is malignant cases predicted benign. The lower-left cell is benign cases predicted malignant, and the lower-right cell is benign cases correctly predicted benign.

Interpret malignant recall alongside benign performance: increasing sensitivity to malignant cases can also increase false alarms on benign cases. The metrics describe this dataset and this particular split; they do not establish how the model will perform on new patients or in clinical use.

## Leakage note for GDC case data

The built-in dataset has one row per case, but GDC data can include multiple samples, aliquots, or files from the same case. If those records are split randomly by row, related data from one patient can land in both training and test sets, making evaluation look better than performance on genuinely unseen patients. Group the split by case or patient identifier so all records from a case stay together.

Leakage can also enter through features that reveal the label or include information collected after diagnosis, and through preprocessing or feature selection performed on the full dataset before splitting. Fit learned preprocessing and selection only on each training split, ideally by keeping those steps inside a pipeline. If the goal is performance on a new cohort or institution, reserve a cohort- or site-based holdout when the data supports it.
