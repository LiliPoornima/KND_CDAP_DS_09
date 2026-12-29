"""SHAP analysis for the Stage 2O-T MLP profile-label approximation."""

from pathlib import Path
import hashlib
import json
import time

import joblib
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import shap

from c02_stage2o_u_shap_explainer import (
    FEATURES, ProfileSHAPExplainer, calculate_global_importance,
    calculate_profile_importance, explain_customer_profile,
)

ROOT = Path(__file__).resolve().parents[2]
DATA_FILE = ROOT / "data" / "financial_inclusion" / "processed" / "fi_component02_final_clustering_matrix.csv"
ASSIGNMENTS_FILE = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy" / "367_final_cluster_assignments.csv"
TAXONOMY_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "34_final_profile_taxonomy"
T_DIR = ROOT / "outputs" / "financial_inclusion" / "reports" / "35_supervised_profile_classification"
MODEL_FILE = ROOT / "models" / "financial_inclusion" / "component02_kmeans_profile_supervised_classifier_stage2ot.joblib"
MODEL_SUMMARY = T_DIR / "376_supervised_classification_summary.json"
OUT = ROOT / "outputs" / "financial_inclusion" / "reports" / "37_xai_shap_analysis"
FIGURES = OUT / "figures"
OUT.mkdir(parents=True, exist_ok=True)
FIGURES.mkdir(parents=True, exist_ok=True)

ID_COL = "wpid_random"
TARGET = "cluster_id"
SEED = 42
BACKGROUND_PER_CLASS = 20
EXPLANATION_PER_CLASS = 400
KERNEL_NSAMPLES = 32
PROFILE_LABELS = {
    "connectivity__score": "Digital connectivity",
    "financial_access__score": "Financial access",
    "digital_financial_usage__score": "Digital financial usage",
    "digital_safety__score": "Digital safety",
    "financial_resilience__score": "Financial resilience",
}
DISPLAY_FEATURES = [PROFILE_LABELS[feature] for feature in FEATURES]


def sha256_file(path):
    digest = hashlib.sha256()
    with open(path, "rb") as file:
        for chunk in iter(lambda: file.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def save_figure(name):
    plt.tight_layout()
    plt.savefig(FIGURES / name, dpi=220, bbox_inches="tight")
    plt.close()


def make_samples(matrix, assignments):
    joined = matrix[[ID_COL] + FEATURES].merge(
        assignments[[ID_COL, TARGET]], on=ID_COL, validate="one_to_one"
    )
    if len(joined) != 46060 or joined[TARGET].nunique() != 5:
        raise ValueError("Expected 46,060 records and all five profile targets.")
    background_indices, explanation_indices = [], []
    for class_id in range(5):
        group_indices = joined.index[joined[TARGET] == class_id].to_numpy()
        shuffled = np.random.default_rng(SEED + class_id).permutation(group_indices)
        background_indices.extend(shuffled[:BACKGROUND_PER_CLASS])
        explanation_indices.extend(shuffled[BACKGROUND_PER_CLASS:BACKGROUND_PER_CLASS + EXPLANATION_PER_CLASS])
    background = joined.loc[background_indices, FEATURES].to_numpy(dtype=float)
    explained = joined.loc[explanation_indices].reset_index(drop=True)
    if explained[TARGET].nunique() != 5 or len(explained) != EXPLANATION_PER_CLASS * 5:
        raise ValueError("Deterministic SHAP sample did not include the expected rows/classes.")
    return joined, background, explained


def check_row(name, passed, detail):
    return {"check": name, "status": "PASS" if passed else "FAIL", "detail": detail}


def main():
    started = time.perf_counter()
    matrix = pd.read_csv(DATA_FILE, low_memory=False)
    assignments = pd.read_csv(ASSIGNMENTS_FILE, low_memory=False)
    taxonomy = pd.read_csv(TAXONOMY_DIR / "361_final_profile_taxonomy.csv")
    dimensions = pd.read_csv(TAXONOMY_DIR / "362_final_profile_dimension_scores.csv")
    gaps = pd.read_csv(TAXONOMY_DIR / "363_final_profile_gap_analysis.csv")
    interpretations = pd.read_csv(TAXONOMY_DIR / "366_final_profile_interpretation_report.csv")
    model_bundle = joblib.load(MODEL_FILE)
    model_summary = json.loads(MODEL_SUMMARY.read_text(encoding="utf-8"))
    model = model_bundle["model"]
    if model_bundle.get("selected_model_name") != "MLP" or model_summary.get("selected_classifier") != "MLP":
        raise ValueError("The selected supervised artifact is not the Stage 2O-T MLP.")
    if model_bundle.get("feature_columns") != FEATURES or np.asarray(model.classes_, dtype=int).tolist() != [0, 1, 2, 3, 4]:
        raise ValueError("Saved MLP feature or class ordering is inconsistent.")
    profile_mapping = model_bundle["profile_id_mapping"]
    if set(profile_mapping) != {str(i) for i in range(5)}:
        raise ValueError("Saved model profile mapping does not contain exactly five classes.")
    for row in taxonomy.itertuples():
        info = profile_mapping[str(int(row.cluster_id))]
        if info["profile_id"] != row.profile_id or info["profile_name"] != row.profile_name:
            raise ValueError("Saved MLP class-to-profile mapping differs from Stage 2O-S taxonomy.")

    joined, background, explained = make_samples(matrix, assignments)
    background_frame = pd.DataFrame(background, columns=FEATURES)
    background_frame.to_csv(OUT / "398_shap_background_sample.csv", index=False)
    explainer = ProfileSHAPExplainer(model, model_bundle, background, seed=SEED, nsamples=KERNEL_NSAMPLES)
    x = explained[FEATURES].to_numpy(dtype=float)
    actual = explained[TARGET].to_numpy(dtype=int)
    probabilities = explainer.predict_proba(x)
    predicted = model.predict(x).astype(int)

    # Smoke-test a small slice before the full requested explanation sample.
    smoke_x = x[:10]
    smoke_values = explainer.shap_values(smoke_x, seed=SEED)
    smoke_probabilities = explainer.predict_proba(smoke_x)
    expected = np.asarray(explainer.explainer.expected_value, dtype=float).reshape(-1)
    smoke_additivity = expected[None, :] + smoke_values.sum(axis=1)
    smoke_error = float(np.max(np.abs(smoke_additivity - smoke_probabilities)))
    repeat_values = explainer.shap_values(smoke_x[:5], seed=SEED)
    repeat_values_2 = explainer.shap_values(smoke_x[:5], seed=SEED)
    reproducibility_error = float(np.max(np.abs(repeat_values - repeat_values_2)))
    if smoke_error > 1e-4 or reproducibility_error > 1e-10:
        raise ValueError(f"SHAP smoke checks failed: additivity={smoke_error}, reproducibility={reproducibility_error}.")

    full_started = time.perf_counter()
    shap_values = explainer.shap_values(x, seed=SEED)
    shap_runtime = time.perf_counter() - full_started
    expected = np.asarray(explainer.explainer.expected_value, dtype=float).reshape(-1)
    additivity = expected[None, :] + shap_values.sum(axis=1)
    additivity_error = np.abs(additivity - probabilities)
    maximum_additivity_error = float(additivity_error.max())
    if maximum_additivity_error > 1e-4:
        raise ValueError(f"Probability-scale SHAP additivity error too large: {maximum_additivity_error}.")
    if shap_values.shape != (len(x), len(FEATURES), 5) or not np.isfinite(shap_values).all():
        raise ValueError("Full SHAP output shape or finite-value validation failed.")

    # For global signed plots, use each row's contribution to its predicted class output.
    predicted_class_shap = np.stack([shap_values[i, :, predicted[i]] for i in range(len(predicted))])
    global_rows = calculate_global_importance(shap_values)
    global_rows["dimension"] = global_rows.feature.map(PROFILE_LABELS)
    global_rows["output_scale"] = "class probability; mean absolute value pooled over rows and five class outputs"
    profile_importance = calculate_profile_importance(shap_values, predicted, model_bundle)
    profile_importance["dimension"] = profile_importance.feature.map(PROFILE_LABELS)

    direction_rows, interpretation_rows = [], []
    for class_id in range(5):
        rows = np.flatnonzero(predicted == class_id)
        if len(rows) == 0:
            raise ValueError(f"No explanation rows predicted as class {class_id}.")
        class_values = shap_values[rows, :, class_id]
        abs_mean = np.abs(class_values).mean(axis=0)
        abs_total = abs_mean.sum()
        signed_mean = class_values.mean(axis=0)
        ranks = np.argsort(-abs_mean)
        for feature_index, feature in enumerate(FEATURES):
            vals = class_values[:, feature_index]
            direction_rows.append({
                "cluster_id": class_id,
                "profile_id": profile_mapping[str(class_id)]["profile_id"],
                "profile_name": profile_mapping[str(class_id)]["profile_name"],
                "feature": feature, "dimension": PROFILE_LABELS[feature],
                "explained_output": "predicted profile class probability",
                "sample_count": int(len(rows)), "mean_signed_shap_probability": float(vals.mean()),
                "median_signed_shap_probability": float(np.median(vals)),
                "standard_deviation_signed_shap": float(vals.std(ddof=1)) if len(vals) > 1 else 0.0,
                "mean_absolute_shap_probability": float(np.abs(vals).mean()),
                "positive_contribution_count": int((vals > 1e-12).sum()),
                "negative_contribution_count": int((vals < -1e-12).sum()),
                "near_zero_contribution_count": int((np.abs(vals) <= 1e-12).sum()),
                "positive_contribution_percent": float((vals > 1e-12).mean() * 100),
                "negative_contribution_percent": float((vals < -1e-12).mean() * 100),
                "q05": float(np.quantile(vals, 0.05)), "q95": float(np.quantile(vals, 0.95)),
            })
        importance_order = [PROFILE_LABELS[FEATURES[i]] for i in ranks]
        top_feature = FEATURES[int(ranks[0])]
        taxonomy_row = taxonomy[taxonomy.cluster_id == class_id].iloc[0]
        profile_dimension = dimensions[dimensions.cluster_id == class_id].set_index("feature")
        profile_gap = gaps[gaps.cluster_id == class_id].set_index("feature")
        largest_gap_feature = profile_gap["relative_gap_unweighted_overall_minus_cluster"].abs().idxmax()
        positive_gaps = profile_gap[profile_gap["relative_gap_unweighted_overall_minus_cluster"] > 0]
        largest_positive_gap_feature = (
            positive_gaps["relative_gap_unweighted_overall_minus_cluster"].idxmax()
            if len(positive_gaps) else None
        )
        same_as_largest_positive_gap = top_feature == largest_positive_gap_feature
        interpretation_rows.append({
            "cluster_id": class_id, "profile_id": profile_mapping[str(class_id)]["profile_id"],
            "profile_name": profile_mapping[str(class_id)]["profile_name"],
            "explanation_sample_count": int(len(rows)),
            "most_influential_dimension_by_mean_absolute_shap": PROFILE_LABELS[top_feature],
            "other_influential_dimensions_ranked": "; ".join(importance_order[1:]),
            "mean_signed_shap_of_top_dimension": float(signed_mean[int(ranks[0])]),
            "top_dimension_profile_mean": float(profile_dimension.loc[top_feature, "unweighted_mean"]),
            "largest_absolute_cohort_relative_gap_dimension": PROFILE_LABELS[largest_gap_feature],
            "largest_cohort_relative_gap": float(profile_gap.loc[largest_gap_feature, "relative_gap_unweighted_overall_minus_cluster"]),
            "largest_positive_shortfall_dimension": PROFILE_LABELS[largest_positive_gap_feature] if largest_positive_gap_feature else "None; all dimensions are at or above cohort means",
            "largest_positive_relative_gap": float(profile_gap.loc[largest_positive_gap_feature, "relative_gap_unweighted_overall_minus_cluster"]) if largest_positive_gap_feature else 0.0,
            "top_shap_and_largest_positive_gap_dimension_match": bool(same_as_largest_positive_gap),
            "model_behaviour_interpretation": (
                f"Among rows predicted as this class, {PROFILE_LABELS[top_feature]} has the largest mean absolute contribution to the class probability. "
                f"Its average signed contribution is {signed_mean[int(ranks[0])]:+.4f}; this is a model association, not a cause."
            ),
            "profile_description_reference": taxonomy_row.profile_description,
            "interpretation_limit": "SHAP explains the supervised MLP approximation of K-Means labels, not real-world outcomes or causal mechanisms.",
        })
    direction = pd.DataFrame(direction_rows)
    interpretations_out = pd.DataFrame(interpretation_rows)

    # Individual examples: first deterministic explanation row predicted into each profile.
    individual_rows = []
    representative_indices = {}
    for class_id in range(5):
        matching = np.flatnonzero((predicted == class_id) & (actual == class_id))
        if len(matching) == 0:
            raise ValueError(f"No correctly reproduced research record found for representative profile {class_id}.")
        index = int(matching[0])
        representative_indices[class_id] = index
        customer_result = explain_customer_profile(
            {feature: float(x[index, j]) for j, feature in enumerate(FEATURES)}, explainer
        )
        probs = probabilities[index]
        contribution = shap_values[index, :, class_id]
        positive_idx = np.argsort(-contribution)
        negative_idx = np.argsort(contribution)
        positive = [
            {"dimension": PROFILE_LABELS[FEATURES[j]], "feature": FEATURES[j], "shap_probability_contribution": float(contribution[j])}
            for j in positive_idx if contribution[j] > 0
        ][:3]
        negative = [
            {"dimension": PROFILE_LABELS[FEATURES[j]], "feature": FEATURES[j], "shap_probability_contribution": float(contribution[j])}
            for j in negative_idx if contribution[j] < 0
        ][:3]
        info = profile_mapping[str(class_id)]
        parts = [f"The MLP's {info['profile_id']} probability is {probs[class_id]:.3f}."]
        if positive:
            parts.append(f"The largest positive contribution is {positive[0]['dimension']} ({positive[0]['shap_probability_contribution']:+.3f}).")
        if negative:
            parts.append(f"The largest negative contribution is {negative[0]['dimension']} ({negative[0]['shap_probability_contribution']:+.3f}).")
        individual_rows.append({
            "profile_id": info["profile_id"], "profile_name": info["profile_name"],
            "predicted_cluster_id": class_id, "true_kmeans_cluster_id_for_research_record": int(actual[index]),
            "prediction_matches_kmeans_label": bool(actual[index] == class_id),
            "five_dimension_scores": json.dumps({feature: float(x[index, j]) for j, feature in enumerate(FEATURES)}),
            "class_probabilities": json.dumps({str(int(cls)): float(probs[position]) for position, cls in enumerate(model.classes_)}),
            "positive_shap_contributions": json.dumps(positive),
            "negative_shap_contributions": json.dumps(negative),
            "expected_background_probability_for_class": float(expected[class_id]),
            "predicted_class_probability": float(probs[class_id]),
            "local_additivity_error": float(abs(expected[class_id] + contribution.sum() - probs[class_id])),
            "natural_language_explanation": " ".join(parts) + " These values describe model behaviour and are not causal or financial-impact estimates.",
        })
    individual = pd.DataFrame(individual_rows)

    # Validation report includes smoke and full-run checks.
    checks = [
        check_row("saved_model_is_selected_mlp", model_bundle.get("selected_model_name") == "MLP", str(type(model).__name__)),
        check_row("feature_order_matches_saved_model", model_bundle.get("feature_columns") == FEATURES, str(model_bundle.get("feature_columns"))),
        check_row("class_order_matches_profile_metadata", np.asarray(model.classes_, dtype=int).tolist() == list(range(5)), str(np.asarray(model.classes_, dtype=int).tolist())),
        check_row("background_size_is_100_and_representative", background.shape == (100, 5), f"shape={background.shape}; 20 rows per true profile"),
        check_row("explanation_sample_is_2000_and_contains_all_profiles", len(x) == 2000 and explained[TARGET].nunique() == 5, f"rows={len(x)}; class_count={explained[TARGET].nunique()}"),
        check_row("shap_shape_is_rows_by_five_features_by_five_classes", shap_values.shape == (2000, 5, 5), str(shap_values.shape)),
        check_row("shap_values_are_finite", bool(np.isfinite(shap_values).all()), f"nonfinite={int((~np.isfinite(shap_values)).sum())}"),
        check_row("probability_additivity_within_tolerance", maximum_additivity_error <= 1e-4, f"max_error={maximum_additivity_error:.3e}"),
        check_row("small_sample_reproducibility", reproducibility_error <= 1e-10, f"max_repeat_difference={reproducibility_error:.3e}"),
        check_row("global_importance_covers_five_features", len(global_rows) == 5 and global_rows.feature.nunique() == 5, f"rows={len(global_rows)}"),
        check_row("profile_importance_covers_all_profiles_and_features", len(profile_importance) == 25, f"rows={len(profile_importance)}"),
        check_row("representative_prediction_matches_explanation_class", bool(individual.predicted_cluster_id.eq(individual.profile_id.str[-2:].astype(int)).all() and individual.prediction_matches_kmeans_label.all()), "five deterministic correctly reproduced profile examples"),
    ]
    checks_frame = pd.DataFrame(checks)
    if (checks_frame.status != "PASS").any():
        raise RuntimeError("One or more SHAP validation checks failed.")

    # Visualisations use predicted-class SHAP values, explicitly on probability output.
    plt.figure(figsize=(8, 5))
    shap.summary_plot(predicted_class_shap, x, feature_names=DISPLAY_FEATURES, plot_type="bar", show=False, max_display=5)
    plt.title("Global mean absolute SHAP importance\n(predicted-class probability output)")
    save_figure("global_shap_bar.png")
    plt.figure(figsize=(9, 6))
    shap.summary_plot(predicted_class_shap, x, feature_names=DISPLAY_FEATURES, show=False, max_display=5)
    plt.title("Global SHAP contributions to each row's predicted class probability")
    save_figure("global_shap_beeswarm.png")
    for class_id in range(5):
        rows = np.flatnonzero(predicted == class_id)
        class_values = shap_values[rows, :, class_id]
        display_name = profile_mapping[str(class_id)]["profile_name"]
        plt.figure(figsize=(8, 5))
        shap.summary_plot(class_values, x[rows], feature_names=DISPLAY_FEATURES, plot_type="bar", show=False, max_display=5)
        plt.title(f"{profile_mapping[str(class_id)]['profile_id']}: {display_name}\nmean absolute class-probability SHAP")
        save_figure(f"profile_c02_p{class_id:02d}_shap.png")
        plt.figure(figsize=(9, 6))
        shap.summary_plot(class_values, x[rows], feature_names=DISPLAY_FEATURES, show=False, max_display=5)
        plt.title(f"{profile_mapping[str(class_id)]['profile_id']}: class-probability SHAP distribution")
        save_figure(f"profile_c02_p{class_id:02d}_beeswarm.png")
    for feature_index in global_rows.sort_values("rank").head(3).index:
        feature_name = global_rows.loc[feature_index, "feature"]
        feature_position = FEATURES.index(feature_name)
        plt.figure(figsize=(7, 5))
        plt.scatter(x[:, feature_position], predicted_class_shap[:, feature_position], s=8, alpha=0.22)
        plt.axhline(0, color="black", linewidth=0.8)
        plt.xlabel(PROFILE_LABELS[feature_name] + " score")
        plt.ylabel("SHAP contribution to predicted-class probability")
        plt.title("SHAP dependence: " + PROFILE_LABELS[feature_name])
        save_figure("dependence_" + feature_name.replace("__score", "") + ".png")
    for class_id, index in representative_indices.items():
        class_values = shap_values[index, :, class_id]
        explanation = shap.Explanation(
            values=class_values, base_values=float(expected[class_id]),
            data=x[index], feature_names=DISPLAY_FEATURES,
        )
        plt.figure(figsize=(8, 5))
        shap.plots.waterfall(explanation, max_display=5, show=False)
        plt.title(f"{profile_mapping[str(class_id)]['profile_id']} example: probability explanation")
        save_figure(f"customer_c02_p{class_id:02d}_waterfall.png")

    # Persist arrays without respondent identifiers so exact values are reproducible.
    np.savez_compressed(
        OUT / "398_shap_explanation_arrays.npz",
        feature_values=x, shap_values=shap_values, class_probabilities=probabilities,
        expected_values=expected, predicted_classes=predicted, true_kmeans_classes=actual,
        class_ids=np.asarray(model.classes_, dtype=int), feature_names=np.asarray(FEATURES),
    )
    global_rows.to_csv(OUT / "390_shap_global_feature_importance.csv", index=False)
    profile_importance.to_csv(OUT / "391_shap_profile_feature_importance.csv", index=False)
    direction.to_csv(OUT / "392_shap_profile_direction_analysis.csv", index=False)
    interpretations_out.to_csv(OUT / "393_shap_profile_interpretation.csv", index=False)
    individual.to_csv(OUT / "394_shap_individual_customer_explanations.csv", index=False)
    checks_frame.to_csv(OUT / "397_shap_validation_checks.csv", index=False)

    # The Stage 2O-T run did not preserve a fitted XGBoost artifact; no secondary model is refit here.
    model_comparison_reason = "Omitted: Stage 2O-T preserved only the selected MLP artifact. No XGBoost artifact was saved, and refitting a secondary model is outside this explanation run; MLP remains primary."
    elapsed = time.perf_counter() - started
    summary = {
        "stage": "2O-U",
        "status": "SHAP_ANALYSIS_COMPLETED",
        "shap_version": shap.__version__,
        "explainer": "shap.KernelExplainer",
        "explainer_rationale": "The saved estimator is a scikit-learn Pipeline(StandardScaler, MLPClassifier), a black-box probability interface not assumed to be compatible with DeepExplainer or GradientExplainer. KernelExplainer wraps the exact saved pipeline predict_proba method.",
        "explained_output_scale": "class probabilities; expected values and SHAP values are on the probability scale, not log-odds",
        "background_sample_size": int(len(background)),
        "background_selection": "20 deterministic respondents sampled without replacement per true K-Means class; all five original score values retained; no identifiers saved",
        "explanation_sample_size": int(len(x)),
        "explanation_selection": "400 deterministic respondents per true K-Means class, sampled without replacement after removing background rows; stratification labels used only for selection and validation, never as SHAP features",
        "kernel_nsamples": KERNEL_NSAMPLES,
        "random_seed": SEED,
        "runtime_seconds_total": elapsed,
        "runtime_seconds_full_shap": shap_runtime,
        "feature_columns_exact_order": FEATURES,
        "class_ids_in_probability_order": [int(value) for value in model.classes_],
        "profile_mapping": profile_mapping,
        "profile_sample_counts_by_predicted_class": {str(i): int((predicted == i).sum()) for i in range(5)},
        "max_additivity_error_probability_scale": maximum_additivity_error,
        "reproducibility_max_absolute_difference": reproducibility_error,
        "xgboost_comparison": model_comparison_reason,
        "input_hashes": {str(DATA_FILE): sha256_file(DATA_FILE), str(ASSIGNMENTS_FILE): sha256_file(ASSIGNMENTS_FILE), str(MODEL_FILE): sha256_file(MODEL_FILE)},
        "interpretation_limits": [
            "The MLP predicts profile labels generated by K-Means using the same five dimension scores.",
            "SHAP explains MLP behaviour, not the original financial-inclusion process or real-world causes.",
            "Importance can depend on feature distributions, feature dependence, the background sample, and explainer configuration.",
            "Results describe the represented 75-economy clustering cohort and are not official financial decisions or outcome predictions.",
            "The K-Means model remains the primary profile assignment model in the customer prediction pipeline.",
        ],
        "outputs": [
            "390_shap_global_feature_importance.csv", "391_shap_profile_feature_importance.csv",
            "392_shap_profile_direction_analysis.csv", "393_shap_profile_interpretation.csv",
            "394_shap_individual_customer_explanations.csv", "396_shap_analysis_summary.json",
            "397_shap_validation_checks.csv", "398_shap_background_sample.csv",
            "398_shap_explanation_arrays.npz", "399_shap_explainer_metadata.json",
        ],
        "figure_directory": str(FIGURES),
    }
    with open(OUT / "399_shap_explainer_metadata.json", "w", encoding="utf-8") as file:
        json.dump({
            "model_artifact": str(MODEL_FILE), "model_sha256": sha256_file(MODEL_FILE),
            "model_name": "MLP", "model_classes": [int(c) for c in model.classes_],
            "feature_columns": FEATURES, "explainer": "shap.KernelExplainer",
            "output_scale": "predict_proba class probabilities", "random_seed": SEED,
            "kernel_nsamples": KERNEL_NSAMPLES, "background_sample_size": int(len(background)),
            "background_sample_path": str(OUT / "398_shap_background_sample.csv"),
            "explanation_sample_size": int(len(x)), "explanation_arrays_path": str(OUT / "398_shap_explanation_arrays.npz"),
            "input_dataset_sha256": sha256_file(DATA_FILE), "class_mapping": profile_mapping,
        }, file, indent=2)
    with open(OUT / "396_shap_analysis_summary.json", "w", encoding="utf-8") as file:
        json.dump(summary, file, indent=2)
    print(json.dumps({
        "status": summary["status"], "shap_version": shap.__version__,
        "background_n": len(background), "explanation_n": len(x),
        "runtime_seconds": elapsed, "max_additivity_error": maximum_additivity_error,
        "global_importance": global_rows[["feature", "mean_absolute_shap_probability", "rank"]].to_dict(orient="records"),
        "output_dir": str(OUT),
    }, indent=2))


if __name__ == "__main__":
    main()
