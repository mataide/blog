"""
MLOps Baseline: Classical ML experiment tracking with MLflow.

Blog section: "MLOps: The Deterministic Baseline"
Requirements: No API keys needed. Uses synthetic data from scikit-learn.

Demonstrates the deterministic evaluation paradigm: train a model,
compute metrics (F1, precision, recall), log everything to MLflow.
"""

import mlflow
from sklearn.ensemble import RandomForestClassifier
from sklearn.metrics import f1_score, precision_score, recall_score
from sklearn.model_selection import train_test_split
from sklearn.datasets import make_classification


def run_experiment() -> dict:
    X, y = make_classification(n_samples=10_000, n_features=20, random_state=42)
    X_train, X_test, y_train, y_test = train_test_split(
        X, y, test_size=0.2, random_state=42
    )

    with mlflow.start_run(run_name="rf-baseline"):
        model = RandomForestClassifier(
            n_estimators=100, max_depth=10, random_state=42
        )
        model.fit(X_train, y_train)
        preds = model.predict(X_test)

        metrics = {
            "f1": f1_score(y_test, preds),
            "precision": precision_score(y_test, preds),
            "recall": recall_score(y_test, preds),
        }

        mlflow.log_params({"n_estimators": 100, "max_depth": 10})
        mlflow.log_metrics(metrics)
        mlflow.sklearn.log_model(model, "model")

    return metrics


if __name__ == "__main__":
    results = run_experiment()
    print("MLOps Baseline Results:")
    for metric, value in results.items():
        print(f"  {metric}: {value:.4f}")
    print("\nView the MLflow UI: mlflow ui --port 5000")
