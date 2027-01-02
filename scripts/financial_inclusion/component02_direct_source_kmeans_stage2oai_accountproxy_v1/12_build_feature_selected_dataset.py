"""Stage 12: create the fixed 16-indicator, one-item-minimum candidate cohort."""

from __future__ import annotations

import json

import numpy as np
import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_stage2oai_accountproxy_v1.pipeline_common import (
    DATA_DIR,
    DATASET_FILE,
    DIMENSIONS,
    FEATURE_SOURCE,
    MINIMUM_VALID_INDICATORS,
    PIPELINE_NAME,
    RAW_FILE,
    REPORT_DIR,
    RESPONSE_MAPPINGS,
    ROOT,
    SCORE_CONTRACT_VERSION,
)

RESPONSE_STATE_CODES = {
    "con1": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "con9": (set([1, 2]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "con12": (set([1, 2, 3, 4, 7]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "con18": (set([1, 2]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "con19": (set([1, 2]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "con21": (set([1, 2]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "con23": (set([1, 2]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "con24": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "con25": (set([1, 2]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "account_fin": (set([0, 1]), {}),
    "fin2": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin25e2": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin26a": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin26b": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin17a": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin17b": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin17c": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin17f": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "fin18": (set([1, 2]), {3: "DONT_KNOW", 4: "REFUSED"}),
    "saved": (set([0, 1]), {}),
    "fin24": (set([1, 2, 3, 4, 5, 6, 7]), {8: "DONT_KNOW", 9: "REFUSED"}),
    "fin24a": (set([1, 2, 3]), {4: "DONT_KNOW", 5: "REFUSED"}),
    "fin24b": (set([1, 2, 3, 4]), {5: "DONT_KNOW", 6: "REFUSED"}),
}
AUXILIARY_SOURCE_COLUMNS = ("fin17a", "fin17b", "fin17c", "fin17f", "fin18")


def _mapped(raw: pd.Series, mapping: dict[int, float]) -> pd.Series:
    return raw.map(mapping).astype("float64")


def _internet_use(frame: pd.DataFrame) -> tuple[pd.Series, pd.Series]:
    """Derive only from CON24=Yes or CON24=No plus a substantive CON25 response."""
    value = pd.Series(np.nan, index=frame.index, dtype="float64")
    state = pd.Series("MISSING", index=frame.index, dtype="object")
    value.loc[frame["con24"].eq(1)] = 1.0
    state.loc[frame["con24"].eq(1)] = "ANSWERED"
    route = frame["con24"].eq(2)
    value.loc[route & frame["con25"].eq(1)] = 1.0
    value.loc[route & frame["con25"].eq(2)] = 0.0
    state.loc[route & frame["con25"].isin([1, 2])] = "ANSWERED"
    state.loc[route & frame["con25"].eq(8)] = "DONT_KNOW"
    state.loc[route & frame["con25"].eq(9)] = "REFUSED"
    state.loc[frame["con24"].eq(3)] = "DONT_KNOW"
    state.loc[frame["con24"].eq(4)] = "REFUSED"
    state.loc[frame["con24"].eq(1)] = "ANSWERED"
    return value, state


def _response_states(frame: pd.DataFrame) -> pd.DataFrame:
    states = pd.DataFrame(index=frame.index)
    for variable, (substantive, non_substantive) in RESPONSE_STATE_CODES.items():
        values = frame[variable]
        state = pd.Series("MISSING", index=frame.index, dtype="object")
        state.loc[values.isin(substantive)] = "ANSWERED"
        for code, label in non_substantive.items():
            state.loc[values.eq(code)] = label
        states[f"state_{variable}"] = state

    for variable in ("con9", "con12", "con18", "con21"):
        states.loc[
            frame[variable].isna() & frame["con1"].eq(2),
            f"state_{variable}",
        ] = "NOT_ASKED"
    states.loc[
        frame["con19"].isna() & frame["con18"].eq(2),
        "state_con19",
    ] = "NOT_ASKED"
    states.loc[
        frame["con25"].isna() & frame["con24"].eq(1),
        "state_con25",
    ] = "NOT_ASKED"
    states.loc[
        frame["fin24a"].isna() & ~frame["fin24"].isin([1, 2, 3, 4, 5, 6]),
        "state_fin24a",
    ] = "NOT_ASKED"
    return states


def _route_audit(frame: pd.DataFrame) -> pd.DataFrame:
    result: list[dict[str, object]] = []

    def add(
        variable: str,
        route: str,
        eligible: pd.Series | None,
        parent_available: bool,
        note: str,
    ) -> None:
        observed = frame[variable].notna()
        eligible_n = int(eligible.sum()) if eligible is not None else None
        observed_eligible = (
            int((observed & eligible).sum()) if eligible is not None else None
        )
        observed_out_of_route = (
            int((observed & ~eligible).sum()) if eligible is not None else None
        )
        result.append(
            {
                "variable": variable,
                "documented_route": route,
                "parent_available": parent_available,
                "eligible_n": eligible_n,
                "observed_n": int(observed.sum()),
                "observed_eligible_n": observed_eligible,
                "observed_out_of_route_n": observed_out_of_route,
                "verification_status": (
                    "ROUTE_CHECKED"
                    if parent_available and eligible is not None
                    else "ROUTE_UNRESOLVED"
                ),
                "notes": note,
            }
        )

    phone_owner = frame["con1"].eq(1)
    add("con9", "CON1=1", phone_owner, True, "Compare observed responses to direct CON1 parent.")
    add("con12", "CON1=1", phone_owner, True, "Compare observed responses to direct CON1 parent.")
    add("con18", "CON1=1", phone_owner, True, "Coverage is limited to connectivity-module economies.")
    add("con21", "CON1=1", phone_owner, True, "Coverage is limited to connectivity-module economies.")
    add(
        "con19",
        "CON18=1",
        frame["con18"].eq(1),
        True,
        "Source item is conditional on a phone lock; only module-covered rows can be assessed.",
    )
    add(
        "con23",
        "Questionnaire: total sample",
        None,
        False,
        "Raw item is observed only among phone owners in 75 economies; source universe conflict remains unresolved.",
    )
    for variable in ("fin25e2", "fin26a", "fin26b"):
        add(
            variable,
            "FIN1=1 OR FIN2=1 OR WP19480_R=1",
            None,
            False,
            "FIN1 and WP19480_R route parents are absent; observed responses are retained but route validation is not claimed.",
        )
    add(
        "fin24a",
        "FIN24 in 1..6",
        frame["fin24"].isin([1, 2, 3, 4, 5, 6]),
        True,
        "Raw FIN24 parent is present; country-localized amount remains a cross-economy limitation.",
    )
    result.append(
        {
            "variable": "saved",
            "documented_route": "FIN17A/B/C/F and FIN18; FIN17B also needs WP19480_R and M24",
            "parent_available": False,
            "eligible_n": None,
            "observed_n": int(frame["saved"].notna().sum()),
            "observed_eligible_n": None,
            "observed_out_of_route_n": None,
            "verification_status": "PUBLISHED_CONSTRUCT_ONLY",
            "notes": "Official saved construct is present; parent states and M24 coverage are insufficient for independent route reconstruction.",
        }
    )
    result.append(
        {
            "variable": "account_fin",
            "documented_route": "Published acc24fin construct from nine source variables",
            "parent_available": False,
            "eligible_n": int(frame["year"].eq(2024).sum()),
            "observed_n": int(frame["account_fin"].notna().sum()),
            "observed_eligible_n": int(frame["account_fin"].notna().sum()),
            "observed_out_of_route_n": None,
            "verification_status": "PUBLISHED_CONSTRUCT_ONLY",
            "notes": "The source formula is verified, but the nine component responses are absent from this labelled file; this is not FIN1.",
        }
    )
    return pd.DataFrame(result)


def build_dataset() -> dict[str, object]:
    if not RAW_FILE.is_file():
        raise FileNotFoundError(f"Raw Global Findex file not found: {RAW_FILE}")
    raw = pd.read_csv(RAW_FILE, low_memory=False)
    required = {
        "year",
        "wpid_random",
        "economy",
        "economycode",
        "wgt",
        *(set(RESPONSE_MAPPINGS) - {"internet_use"}),
        "con24",
        "con25",
        "fin24",
        *AUXILIARY_SOURCE_COLUMNS,
    }
    missing = sorted(required - set(raw.columns))
    if missing:
        raise ValueError(f"Raw data is missing required feature/source columns: {missing}")

    wave = raw.loc[raw["year"].eq(2024)].copy()
    if wave.empty:
        raise ValueError("No 2024 Global Findex observations were found.")
    if wave["wpid_random"].isna().any() or wave["wpid_random"].duplicated().any():
        raise ValueError("The 2024 respondent identifier must be present and unique.")

    response_states = _response_states(wave)
    for variable in set(RESPONSE_MAPPINGS) - {"internet_use"}:
        wave[f"source_{variable}"] = wave[variable]
    for variable in ("con24", "con25", "fin24", *AUXILIARY_SOURCE_COLUMNS):
        wave[f"source_{variable}"] = wave[variable]
    for column in response_states:
        wave[column] = response_states[column]

    mapped = pd.DataFrame(index=wave.index)
    for variable, mapping in RESPONSE_MAPPINGS.items():
        if variable == "internet_use":
            value, state = _internet_use(wave)
            mapped[variable] = value
            wave["state_internet_use"] = state
        else:
            mapped[variable] = _mapped(wave[variable], mapping)
        wave[f"indicator_{variable}"] = mapped[variable]

    # Preserve the fixed 16-item proposal and compute each available-item mean.
    for dimension, features in DIMENSIONS.items():
        item_frame = mapped[list(features)]
        wave[f"{dimension}__valid_indicator_count"] = item_frame.notna().sum(axis=1)
        wave[dimension] = item_frame.mean(axis=1, skipna=True).where(
            item_frame.notna().sum(axis=1) >= MINIMUM_VALID_INDICATORS
        )
    complete = wave[list(DIMENSIONS)].notna().all(axis=1)
    selected = wave.loc[complete].copy()

    selected.insert(0, "research_version", PIPELINE_NAME)
    selected.insert(1, "score_contract_version", SCORE_CONTRACT_VERSION)
    selected.rename(columns={"wpid_random": "respondent_id"}, inplace=True)
    ordered = [
        "research_version",
        "score_contract_version",
        "respondent_id",
        "economy",
        "economycode",
        "year",
        "wgt",
        *(f"source_{variable}" for variable in RESPONSE_MAPPINGS if variable != "internet_use"),
        *(f"source_{variable}" for variable in ("con24", "con25", "fin24", *AUXILIARY_SOURCE_COLUMNS)),
        *(f"indicator_{variable}" for variable in RESPONSE_MAPPINGS),
        *(f"state_{variable}" for variable in RESPONSE_STATE_CODES),
        "state_internet_use",
        *(f"{name}__valid_indicator_count" for name in DIMENSIONS),
        *DIMENSIONS.keys(),
        "con24",
        "con25",
        "fin24",
    ]
    selected = selected[list(dict.fromkeys(ordered))]
    for dimension in DIMENSIONS:
        if not selected[dimension].between(0.0, 1.0).all():
            raise ValueError(f"Out-of-range score found in {dimension}.")

    DATA_DIR.mkdir(parents=True, exist_ok=True)
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    selected.to_csv(DATASET_FILE, index=False, encoding="utf-8-sig")

    feature_rows: list[dict[str, object]] = []
    for dimension, features in DIMENSIONS.items():
        for variable in features:
            details = FEATURE_SOURCE[variable]
            valid_n = int(mapped[variable].notna().sum())
            feature_rows.append(
                {
                    "variable": variable,
                    "dimension": dimension,
                    "source_question_id": details["question_id"],
                    "official_source_question": details["question"],
                    "response_mapping": json.dumps(RESPONSE_MAPPINGS[variable], sort_keys=True),
                    "valid_respondent_count": valid_n,
                    "missingness_pct": round(100.0 * (len(wave) - valid_n) / len(wave), 4),
                    "routing_requirements": details["route"],
                    "verification_status": details["verification"],
                    "reason_for_inclusion": details["reason"],
                    "reverse_coded": variable in {"con21", "con23"},
                    "officer_form_collectable_as_single_direct_item": variable
                    not in {"account_fin", "saved", "internet_use"},
                    "population_n": len(wave),
                }
            )
    feature_register = pd.DataFrame(feature_rows)

    dimension_rows = []
    for dimension in DIMENSIONS:
        coverage_n = int(wave[dimension].notna().sum())
        dimension_rows.append(
            {
                "dimension": dimension,
                "min_valid_indicators": MINIMUM_VALID_INDICATORS,
                "population_n": len(wave),
                "valid_score_n": coverage_n,
                "missing_score_n": len(wave) - coverage_n,
                "missing_score_pct": round(100.0 * (len(wave) - coverage_n) / len(wave), 4),
                "selected_cohort_n": len(selected),
            }
        )
    dimension_coverage = pd.DataFrame(dimension_rows)
    distribution_rows = []
    for dimension in DIMENSIONS:
        for population, values in (
            ("full_2024_wave", wave[dimension].dropna()),
            ("selected_complete_score_cohort", selected[dimension].dropna()),
        ):
            distribution_rows.append(
                {
                    "dimension": dimension,
                    "population": population,
                    "valid_n": int(values.count()),
                    "mean": float(values.mean()) if not values.empty else np.nan,
                    "std": float(values.std()) if len(values) > 1 else np.nan,
                    "minimum": float(values.min()) if not values.empty else np.nan,
                    "p25": float(values.quantile(0.25)) if not values.empty else np.nan,
                    "median": float(values.median()) if not values.empty else np.nan,
                    "p75": float(values.quantile(0.75)) if not values.empty else np.nan,
                    "maximum": float(values.max()) if not values.empty else np.nan,
                }
            )
    dimension_distribution = pd.DataFrame(distribution_rows)
    dimension_values = selected[list(DIMENSIONS)]
    pearson = dimension_values.corr(method="pearson")
    spearman = dimension_values.corr(method="spearman")
    correlation_rows = [
        {
            "dimension_a": first,
            "dimension_b": second,
            "pearson_r": float(pearson.loc[first, second]),
            "spearman_rho": float(spearman.loc[first, second]),
            "n": len(dimension_values),
        }
        for first_index, first in enumerate(DIMENSIONS)
        for second in list(DIMENSIONS)[first_index + 1 :]
    ]
    dimension_correlations = pd.DataFrame(correlation_rows)
    economy_coverage = (
        wave.assign(selected_cohort=complete)
        .groupby(["economycode", "economy"], dropna=False)
        .agg(
            population_n=("respondent_id" if "respondent_id" in wave else "wpid_random", "size"),
            selected_cohort_n=("selected_cohort", "sum"),
        )
        .reset_index()
    )
    economy_coverage["selected_pct"] = (
        100.0 * economy_coverage["selected_cohort_n"] / economy_coverage["population_n"]
    ).round(4)

    route_audit = _route_audit(wave)
    feature_register.to_csv(REPORT_DIR / "12_feature_register.csv", index=False, encoding="utf-8-sig")
    feature_register[
        [
            "variable",
            "dimension",
            "source_question_id",
            "official_source_question",
            "routing_requirements",
            "verification_status",
        ]
    ].to_csv(
        REPORT_DIR / "12_source_question_mapping.csv",
        index=False,
        encoding="utf-8-sig",
    )
    feature_register[
        [
            "variable",
            "dimension",
            "response_mapping",
            "reverse_coded",
            "valid_respondent_count",
            "missingness_pct",
        ]
    ].to_csv(
        REPORT_DIR / "12_coverage_and_missingness.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dimension_scoring = pd.DataFrame(
        [
            {
                "dimension": dimension,
                "indicator_variables": ";".join(features),
                "scoring_formula": "unweighted arithmetic mean of mapped valid indicators",
                "minimum_valid_indicators": MINIMUM_VALID_INDICATORS,
                "indicator_weights": "equal",
                "score_range": "[0,1]",
                "missing_and_non_substantive_policy": (
                    "Exclude unavailable/non-substantive item values from numerator and denominator; "
                    "do not impute or infer No."
                ),
                "unavailable_rule": "No valid mapped indicator in this dimension.",
                "dimension_specific_caveat": {
                    "Financial Access": "account_fin is an official published construct proxy, not FIN1.",
                    "Digital Financial Usage": "Historical FIN1/WP19480_R route audit cannot be completed.",
                    "Digital Safety": "CON23 universe conflict; safety module is absent in 65 source economies.",
                    "Financial Resilience": "saved is the published construct; form derivation is not proven equivalent.",
                }.get(dimension, "No dimension-specific exception to the candidate score formula."),
            }
            for dimension, features in DIMENSIONS.items()
        ]
    )
    dimension_scoring.to_csv(
        REPORT_DIR / "12_dimension_scoring_specification.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dimension_coverage.to_csv(REPORT_DIR / "12_dimension_coverage.csv", index=False, encoding="utf-8-sig")
    dimension_distribution.to_csv(
        REPORT_DIR / "12_dimension_distribution.csv",
        index=False,
        encoding="utf-8-sig",
    )
    dimension_correlations.to_csv(
        REPORT_DIR / "12_dimension_correlations.csv",
        index=False,
        encoding="utf-8-sig",
    )
    economy_coverage.to_csv(REPORT_DIR / "12_economy_coverage.csv", index=False, encoding="utf-8-sig")
    route_audit.to_csv(REPORT_DIR / "12_route_source_audit.csv", index=False, encoding="utf-8-sig")

    original_vs_reduced = pd.DataFrame(
        [
            {
                "dimension": "Digital Connectivity",
                "original_indicators": "internet_use; con9; con12",
                "original_count": 3,
                "proposed_indicators": "con1; internet_use; con9; con12",
                "proposed_count": 4,
                "difference_and_evidence": "Adds direct CON1; CON24/CON25 source derivation is stricter than the published binary.",
            },
            {
                "dimension": "Financial Access",
                "original_indicators": "account; account_mob; fin2",
                "original_count": 3,
                "proposed_indicators": "account_fin proxy; fin2",
                "proposed_count": 2,
                "difference_and_evidence": "The fixed proposal uses published acc24fin as an explicitly authorized proxy, not as FIN1.",
            },
            {
                "dimension": "Digital Financial Usage",
                "original_indicators": "anydigpayment; pay_utilities; receive_wages; receive_transfers; domestic_remittances",
                "original_count": 5,
                "proposed_indicators": "fin25e2; fin26a; fin26b",
                "proposed_count": 3,
                "difference_and_evidence": "Moves from constructed variables to direct observed transaction items; historical FIN1/WP19480_R routes remain unverified.",
            },
            {
                "dimension": "Digital Safety",
                "original_indicators": "con18; con19; con21; con23",
                "original_count": 4,
                "proposed_indicators": "con18; con19; con21; con23",
                "proposed_count": 4,
                "difference_and_evidence": "Same items, with CON21/CON23 reverse-coded; CON23 universe conflict remains.",
            },
            {
                "dimension": "Financial Resilience",
                "original_indicators": "saved; fin24a; fin24b",
                "original_count": 3,
                "proposed_indicators": "saved; fin24a; fin24b",
                "proposed_count": 3,
                "difference_and_evidence": "Same items; FIN24B direction is made increasing; saved/form equivalence and FIN24A localization remain unresolved.",
            },
        ]
    )
    original_vs_reduced.insert(0, "research_version", PIPELINE_NAME)
    original_vs_reduced["minimum_valid_indicators"] = MINIMUM_VALID_INDICATORS
    original_vs_reduced["existing_model_compatible"] = False
    original_vs_reduced["design_summary"] = (
        "Original contract: 19 input slots (18 scored indicators plus a route input); "
        "reduced proposal: 16 scored indicators."
    )
    original_vs_reduced.to_csv(
        REPORT_DIR / "12_original_vs_reduced_design.csv", index=False, encoding="utf-8-sig"
    )

    summary: dict[str, object] = {
        "research_version": PIPELINE_NAME,
        "score_contract_version": SCORE_CONTRACT_VERSION,
        "source_file": str(RAW_FILE.relative_to(ROOT)),
        "source_wave": 2024,
        "source_rows": len(wave),
        "source_economies": int(wave["economycode"].nunique()),
        "selected_indicators": sum(len(features) for features in DIMENSIONS.values()),
        "minimum_valid_indicators_per_dimension": MINIMUM_VALID_INDICATORS,
        "cohort_rule": "At least one substantively mapped item in each of the five dimensions; no imputation.",
        "selected_rows": len(selected),
        "selected_economies": int(selected["economycode"].nunique()),
        "respondent_ids_unique": bool(selected["respondent_id"].is_unique),
        "internet_use_valid_n": int(mapped["internet_use"].notna().sum()),
        "internet_use_missing_n": int(mapped["internet_use"].isna().sum()),
        "internet_use_dont_know_refused_parent_n": int(
            wave["con24"].isin([3, 4]).sum()
        ),
        "route_audit_status": "PARTIAL; digital-use and constructed-savings parents unavailable",
        "account_fin_status": "Published acc24fin proxy; not equivalent to FIN1 and not direct form response.",
        "model_validation_status": "NOT_YET_RUN",
    }
    (REPORT_DIR / "12_dataset_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    report = [
        "# Stage 12 — Feature-selected cohort",
        "",
        f"- Version: `{PIPELINE_NAME}`",
        f"- Scoring contract: `{SCORE_CONTRACT_VERSION}`",
        f"- Raw 2024 observations: {len(wave):,} across {wave['economycode'].nunique()} economies.",
        f"- Fixed candidate indicators: 16; one substantive indicator is sufficient per dimension.",
        f"- Selected rows: {len(selected):,} across {selected['economycode'].nunique()} economies.",
        "- Selection requires a valid score in all five dimensions; no imputation is used.",
        "- Stage 12 also reports full-wave and selected-cohort score distributions and pairwise correlations.",
        "- CON24/CON25 uses CON25 only when CON24=No. Parent DK/refusal and child DK/refusal remain unavailable.",
        "- The official CON25 route includes CON24=No, Don't know, and Refused; the stricter score intentionally leaves the latter two parent states unavailable.",
        "- `account_fin` is the published `acc24fin` construct used as an authorized proxy, not as FIN1.",
        "- Original source codes and item response states are retained in the selected file; routed skips are marked NOT_ASKED only where parent evidence supports that state.",
        "- Digital-use route parents and raw savings route-state completeness remain unresolved; observed values are not treated as route-validated.",
        "",
        "The cohort size is a reproducible consequence of the source data, response mappings, and stated minimum-item rule; it is not forced.",
    ]
    (REPORT_DIR / "12_stage_report.md").write_text("\n".join(report) + "\n", encoding="utf-8")
    return summary


def main() -> None:
    summary = build_dataset()
    print(
        "Stage 12 complete: "
        f"{summary['selected_rows']:,} rows, "
        f"{summary['selected_economies']} economies."
    )


if __name__ == "__main__":
    main()
