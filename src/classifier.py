"""Tune and evaluate a classifier on scikit-learn's breast cancer data."""

from sklearn.datasets import load_breast_cancer
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score,
    classification_report,
    confusion_matrix,
    make_scorer,
    recall_score,
)
from sklearn.model_selection import GridSearchCV, StratifiedKFold, train_test_split
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler


def main() -> None:
    dataset = load_breast_cancer(as_frame=True)
    features = dataset.data
    target = dataset.target

    print(f"Cases: {features.shape[0]}")
    print(f"Features: {features.shape[1]}")
    print("Class counts:")
    for label, count in target.value_counts().sort_index().items():
        print(f"  {dataset.target_names[label]}: {count}")

    X_train, X_test, y_train, y_test = train_test_split(
        features,
        target,
        test_size=0.2,
        random_state=42,
        stratify=target,
    )

    pipeline = Pipeline(
        [
            ("scale", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1_000, random_state=42)),
        ]
    )
    cv = StratifiedKFold(n_splits=5, shuffle=True, random_state=42)
    malignant_recall = make_scorer(recall_score, pos_label=0)
    search = GridSearchCV(
        estimator=pipeline,
        param_grid={"classifier__C": [0.01, 0.1, 1, 10, 100]},
        scoring=malignant_recall,
        cv=cv,
        refit=True,
    )
    search.fit(X_train, y_train)
    predictions = search.predict(X_test)

    print("\nTraining-only cross-validation:")
    print(f"  Selection metric (malignant recall): {search.best_score_:.3f}")
    print(f"  Selected regularization C: {search.best_params_['classifier__C']}")
    print(f"\nHeld-out accuracy: {accuracy_score(y_test, predictions):.3f}")
    print("\nClassification report:")
    print(
        classification_report(
            y_test,
            predictions,
            labels=range(len(dataset.target_names)),
            target_names=dataset.target_names,
            zero_division=0,
        )
    )
    print("Confusion matrix (rows=true, columns=predicted):")
    print(confusion_matrix(y_test, predictions, labels=range(len(dataset.target_names))))


if __name__ == "__main__":
    main()
