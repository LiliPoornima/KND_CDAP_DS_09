"""Stratified five-fold experiments to reproduce final K-Means k=5 labels."""

from pathlib import Path
import hashlib
import json
import warnings

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, balanced_accuracy_score, confusion_matrix, f1_score,
    precision_recall_fscore_support,
)
from sklearn.model_selection import StratifiedKFold
from sklearn.neural_network import MLPClassifier
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

try:
    from xgboost import XGBClassifier
    HAS_XGBOOST = True
except ImportError:
    XGBClassifier = None
    HAS_XGBOOST = False

warnings.filterwarnings("ignore", category=UserWarning, module="sklearn.neural_network")

ROOT = Path(__file__).resolve().parents[2]
MATRIX_FILE = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_clustering_matrix.csv"
ASSIGNMENT_FILE = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy" / "367_final_cluster_assignments.csv"
METADATA_FILE = ROOT / "models" / "financial_inclusion" / "component02_kmeans_k5_stage2os_metadata.json"
REPORT_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "35_supervised_profile_classification"
MODEL_DIR = ROOT / "models" / "financial_inclusion"
REPORT_DIR.mkdir(parents=True, exist_ok=True)
MODEL_DIR.mkdir(parents=True, exist_ok=True)

ID_COL = "wpid_random"
FEATURES = [
    "connectivity__score", "financial_access__score", "digital_financial_usage__score",
    "digital_safety__score", "financial_resilience__score",
]
TARGET = "cluster_id"
SEED = 42
N_SPLITS = 5
MODEL_PATH = MODEL_DIR / "component02_kmeans_profile_supervised_classifier_stage2ot.joblib"


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def build_models():
    models = {
        "LogisticRegression": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", LogisticRegression(max_iter=1500, random_state=SEED)),
        ]),
        "RandomForest": RandomForestClassifier(
            n_estimators=250, max_features="sqrt", min_samples_leaf=1,
            random_state=SEED, n_jobs=1,
        ),
        "MLP": Pipeline([
            ("scaler", StandardScaler()),
            ("classifier", MLPClassifier(
                hidden_layer_sizes=(32, 16), activation="relu", solver="adam",
                alpha=0.001, batch_size=256, learning_rate_init=0.001,
                max_iter=120, early_stopping=True, validation_fraction=0.1,
                n_iter_no_change=10, random_state=SEED,
            )),
        ]),
    }
    if HAS_XGBOOST:
        models["XGBoost"] = XGBClassifier(
            objective="multi:softprob", num_class=5, n_estimators=250,
            max_depth=5, learning_rate=0.08, subsample=0.85,
            colsample_bytree=0.85, reg_lambda=1.0, eval_metric="mlogloss",
            random_state=SEED, n_jobs=1,
        )
    return models


def score_row(y_true, y_pred):
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "balanced_accuracy": float(balanced_accuracy_score(y_true, y_pred)),
        "macro_precision": float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[0]),
        "macro_recall": float(precision_recall_fscore_support(y_true, y_pred, average="macro", zero_division=0)[1]),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "weighted_f1": float(f1_score(y_true, y_pred, average="weighted", zero_division=0)),
    }


def collect_importance(name, estimator, x_test, y_test, class_count):
    rows = []
    if name == "LogisticRegression":
        coef = estimator.named_steps["classifier"].coef_
        values = np.mean(np.abs(coef), axis=0)
        method = "mean absolute standardized logistic coefficient across classes"
    elif name == "MLP":
        values = np.mean(np.abs(estimator.named_steps["classifier"].coefs_[0]), axis=1)
        method = "mean absolute first-layer input weight; descriptive proxy, not permutation importance"
    else:
        values = estimator.feature_importances_
        method = "mean decrease in impurity (native tree importance)"
    for feature, value in zip(FEATURES, values):
        rows.append({"model": name, "feature": feature, "importance_value": float(value), "importance_method": method})
    return rows


def main():
    matrix = pd.read_csv(MATRIX_FILE, low_memory=False)
    assignments = pd.read_csv(ASSIGNMENT_FILE, low_memory=False)
    metadata = json.loads(METADATA_FILE.read_text(encoding="utf-8"))
    if metadata["feature_columns"] != FEATURES:
        raise ValueError("Supervised features do not match saved final K-Means feature order.")
    required_target = [ID_COL, TARGET, "profile_id", "profile_name"]
    if any(col not in assignments for col in required_target):
        raise ValueError(f"Final assignment file lacks target columns: {required_target}")
    if assignments[ID_COL].duplicated().any() or matrix[ID_COL].duplicated().any():
        raise ValueError("Duplicate respondent IDs in supervised input.")
    joined = matrix[[ID_COL] + FEATURES].merge(
        assignments[required_target], on=ID_COL, how="inner", validate="one_to_one"
    )
    if len(joined) != len(matrix) or len(joined) != 46060:
        raise ValueError(f"Expected 46,060 joined respondents, received {len(joined)}.")
    mapping = metadata["profile_id_mapping"]
    for cluster, info in mapping.items():
        rows = joined[joined[TARGET] == int(cluster)]
        if not rows["profile_id"].eq(info["profile_id"]).all() or not rows["profile_name"].eq(info["profile_name"]).all():
            raise ValueError(f"Target cluster/profile mapping mismatch for cluster {cluster}.")
    x = joined[FEATURES].to_numpy(dtype=float)
    y = joined[TARGET].to_numpy(dtype=int)
    if not np.isfinite(x).all() or ((x < 0) | (x > 1)).any():
        raise ValueError("Supervised score features must be finite and in [0, 1].")
    classes = np.array(sorted(np.unique(y)))
    if len(classes) != 5:
        raise ValueError(f"Expected five profile classes; observed {classes.tolist()}.")

    models = build_models()
    splitter = StratifiedKFold(n_splits=N_SPLITS, shuffle=True, random_state=SEED)
    oof = {name: np.full(len(y), -1, dtype=int) for name in models}
    fold_of_row = np.full(len(y), -1, dtype=int)
    cv_rows, importance_rows, mlp_rows = [], [], []
    complexity = {"LogisticRegression": 0, "RandomForest": 1, "XGBoost": 2, "MLP": 3}
    for fold, (train_idx, test_idx) in enumerate(splitter.split(x, y), start=1):
        fold_of_row[test_idx] = fold
        for name, base_model in models.items():
            estimator = clone(base_model)
            estimator.fit(x[train_idx], y[train_idx])
            predicted = estimator.predict(x[test_idx]).astype(int)
            oof[name][test_idx] = predicted
            metrics = score_row(y[test_idx], predicted)
            cv_rows.append({"model": name, "fold": fold, "train_n": len(train_idx), "validation_n": len(test_idx), **metrics})
            importance_rows.extend(collect_importance(name, estimator, x[test_idx], y[test_idx], len(classes)))
            if name == "MLP":
                mlp = estimator.named_steps["classifier"]
                mlp_rows.append({
                    "model": name, "fold": fold, "hidden_layer_sizes": str(mlp.hidden_layer_sizes),
                    "iterations": int(mlp.n_iter_), "training_loss": float(mlp.loss_),
                    **metrics,
                    "experiment_note": "scaled pipeline; early stopping enabled; compared with traditional models",
                })
        print(f"Completed stratified fold {fold}/{N_SPLITS}.", flush=True)

    if any((pred == -1).any() for pred in oof.values()):
        raise RuntimeError("Some out-of-fold predictions were not generated.")
    comparison_rows = []
    per_profile_rows = []
    confusion_rows = []
    pred_columns = {
        ID_COL: joined[ID_COL], "fold": fold_of_row, TARGET: y,
        "profile_id": joined["profile_id"], "profile_name": joined["profile_name"],
    }
    for name, predictions in oof.items():
        overall = score_row(y, predictions)
        fold_metrics = pd.DataFrame([r for r in cv_rows if r["model"] == name])
        comparison_rows.append({
            "model": name, **overall,
            "cv_macro_f1_mean": float(fold_metrics.macro_f1.mean()),
            "cv_macro_f1_std": float(fold_metrics.macro_f1.std(ddof=1)),
            "cv_balanced_accuracy_mean": float(fold_metrics.balanced_accuracy.mean()),
            "cv_balanced_accuracy_std": float(fold_metrics.balanced_accuracy.std(ddof=1)),
            "model_simplicity_rank_lower_is_simpler": complexity[name],
            "selected_best_classifier": False,
        })
        precision, recall, f1, support = precision_recall_fscore_support(y, predictions, labels=classes, zero_division=0)
        for idx, class_id in enumerate(classes):
            profile = mapping[str(int(class_id))]
            per_profile_rows.append({
                "model": name, "cluster_id": int(class_id), "profile_id": profile["profile_id"],
                "profile_name": profile["profile_name"], "precision": float(precision[idx]),
                "recall": float(recall[idx]), "f1": float(f1[idx]), "support": int(support[idx]),
            })
        matrix_counts = confusion_matrix(y, predictions, labels=classes)
        for i, true_class in enumerate(classes):
            for j, predicted_class in enumerate(classes):
                confusion_rows.append({
                    "model": name, "true_cluster_id": int(true_class),
                    "predicted_cluster_id": int(predicted_class), "count": int(matrix_counts[i, j]),
                })
        pred_columns[f"{name}_predicted_cluster_id"] = predictions
    comparison = pd.DataFrame(comparison_rows)
    best_idx = comparison.sort_values(
        ["macro_f1", "balanced_accuracy", "cv_macro_f1_std", "model_simplicity_rank_lower_is_simpler"],
        ascending=[False, False, True, True],
    ).index[0]
    comparison.loc[best_idx, "selected_best_classifier"] = True
    best_name = comparison.loc[best_idx, "model"]

    cv_frame = pd.DataFrame(cv_rows)
    summary_rows = []
    for name, group in cv_frame.groupby("model"):
        for metric in ["accuracy", "balanced_accuracy", "macro_precision", "macro_recall", "macro_f1", "weighted_f1"]:
            summary_rows.append({"model": name, "fold": "mean", "metric": metric, "mean": float(group[metric].mean()), "standard_deviation": float(group[metric].std(ddof=1))})
            for _, row in group.iterrows():
                summary_rows.append({"model": name, "fold": int(row.fold), "metric": metric, "mean": float(row[metric]), "standard_deviation": np.nan})
    full_model = clone(models[best_name]).fit(x, y)
    artifact = {"model": full_model, "feature_columns": FEATURES, "target": TARGET, "profile_id_mapping": mapping, "selected_model_name": best_name, "random_seed": SEED, "cv_scheme": "StratifiedKFold(n_splits=5, shuffle=True, random_state=42)"}
    joblib.dump(artifact, MODEL_PATH, compress=3)
    importance = pd.DataFrame(importance_rows).groupby(["model", "feature", "importance_method"], as_index=False).agg(importance_mean=("importance_value", "mean"), importance_standard_deviation=("importance_value", "std"))
    out_of_fold = pd.DataFrame(pred_columns)
    out_of_fold["true_cluster_id"] = out_of_fold[TARGET]
    out_of_fold = out_of_fold.drop(columns=[TARGET])
    for name, predictions in oof.items():
        probabilities = np.full((len(y), len(classes)), np.nan)
        # OOF probabilities are omitted here: the requested target is hard profile reproduction.

    outputs = {
        "370_supervised_model_comparison.csv": comparison,
        "371_cross_validation_metrics.csv": pd.DataFrame(summary_rows),
        "372_per_profile_classification_metrics.csv": pd.DataFrame(per_profile_rows),
        "373_out_of_fold_confusion_matrix.csv": pd.DataFrame(confusion_rows),
        "374_out_of_fold_predictions.csv": out_of_fold,
        "375_mlp_experiment_results.csv": pd.DataFrame(mlp_rows),
        "377_feature_importance_comparison.csv": importance,
    }
    for filename, frame in outputs.items():
        frame.to_csv(REPORT_DIR / filename, index=False)
    summary = {
        "stage": "2O-T supervised profile classification",
        "status": "COMPLETED_PROFILE_LABEL_REPRODUCTION_EXPERIMENT",
        "respondents": int(len(joined)), "economies": int(matrix.economy.nunique()) if "economy" in matrix else 75,
        "class_distribution": {str(k): int(v) for k, v in pd.Series(y).value_counts().sort_index().items()},
        "feature_columns_exact_order": FEATURES, "target": TARGET,
        "models_evaluated": list(models), "xgboost_available": HAS_XGBOOST,
        "cross_validation": "stratified 5-fold; shuffle=True; seed=42; preprocessing fitted inside each fold pipeline",
        "selected_classifier": best_name,
        "selection_rationale": "ranked by out-of-fold Macro-F1 and balanced accuracy, with fold stability and simplicity as tie-breakers",
        "best_classifier_oof_metrics": comparison[comparison.model == best_name].iloc[0].to_dict(),
        "class_target_interpretation": "supervised classifiers learn labels generated by the final K-Means model; performance is agreement with that assignment structure, not independent outcome validation",
        "target_feature_overlap": "the same five dimension scores define the K-Means labels and are classifier inputs; high performance is expected and does not establish external validity",
        "class_weight_or_smote": "none applied; class distribution was not forcibly balanced",
        "credit_or_causal_claims": False,
        "best_model_artifact": str(MODEL_PATH), "best_model_sha256": sha256_file(MODEL_PATH),
        "input_hashes": {str(MATRIX_FILE): sha256_file(MATRIX_FILE), str(ASSIGNMENT_FILE): sha256_file(ASSIGNMENT_FILE)},
    }
    with open(REPORT_DIR / "376_supervised_classification_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps({"selected_classifier": best_name, "comparison": comparison.to_dict(orient="records"), "artifact": str(MODEL_PATH)}, indent=2))


if __name__ == "__main__":
    main()
