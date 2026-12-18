import json

import joblib
from sklearn.ensemble import HistGradientBoostingClassifier, RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import average_precision_score, f1_score, precision_score, recall_score
from sklearn.metrics import roc_auc_score
from sklearn.model_selection import train_test_split

from common import FEATURES, MODEL_PATH, THRESHOLD, build_pipeline
from data import load_data

SEED = 42


def evaluate(pipeline, x_test, y_test):
    probabilities = pipeline.predict_proba(x_test)[:, 1]
    predicted = (probabilities >= THRESHOLD).astype(int)
    return {
        "pr_auc": round(average_precision_score(y_test, probabilities), 4),
        "roc_auc": round(roc_auc_score(y_test, probabilities), 4),
        "f1": round(f1_score(y_test, predicted), 4),
        "precision": round(precision_score(y_test, predicted), 4),
        "recall": round(recall_score(y_test, predicted), 4),
    }


def main():
    frame, source = load_data()
    print(f"Data source: {source}, rows: {len(frame)}, failure rate: {frame.machine_failure.mean():.2%}")
    x_train, x_test, y_train, y_test = train_test_split(
        frame[FEATURES], frame["machine_failure"],
        test_size=0.2, stratify=frame["machine_failure"], random_state=SEED,
    )
    models = {
        "logistic_regression": LogisticRegression(class_weight="balanced", max_iter=2000),
        "random_forest": RandomForestClassifier(
            n_estimators=200, class_weight="balanced_subsample", random_state=SEED
        ),
        "hist_gradient_boosting": HistGradientBoostingClassifier(
            class_weight="balanced", random_state=SEED
        ),
    }
    results = {}
    fitted = {}
    for name, model in models.items():
        pipeline = build_pipeline(model)
        pipeline.fit(x_train, y_train)
        fitted[name] = pipeline
        results[name] = evaluate(pipeline, x_test, y_test)
        print(name, results[name])
    best = max(results, key=lambda key: results[key]["pr_auc"])
    joblib.dump(fitted[best], MODEL_PATH)
    with open("metrics.json", "w", encoding="utf-8") as file:
        json.dump({"selected_model": best, "results": results}, file, indent=2)
    print(f"Saved best model ({best}) to {MODEL_PATH}")


if __name__ == "__main__":
    main()
