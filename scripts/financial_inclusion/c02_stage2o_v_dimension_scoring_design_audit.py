
from pathlib import Path
import json
import pandas as pd

ROOT = Path(__file__).resolve().parents[2]

SOURCE = (
    ROOT / "data/financial_inclusion/processed/"
    / "fi_component02_final_5d_cohort.csv"
)

OUT = (
    ROOT / "outputs/financial_inclusion/reports/"
    / "26_dimension_scoring_design"
)
OUT.mkdir(parents=True, exist_ok=True)


# Codebook-based response categories.
FEATURES = {
    "con1": {
        "dimension": "Connectivity",
        "type": "Binary",
        "codes": {
            1: "Yes - owns a mobile phone",
            2: "No",
            3: "Don't know",
            4: "Refused",
        },
        "direction": "Positive",
        "proposal": "Binary phone ownership indicator",
        "concern": "Basic connectivity indicator",
    },
    "internet_use": {
        "dimension": "Connectivity",
        "type": "Binary",
        "codes": {
            1: "Used internet in past three months",
            0: "Did not use internet in past three months",
        },
        "direction": "Positive",
        "proposal": "Binary internet-use indicator",
        "concern": "Strongly related to other connectivity indicators",
    },
    "con9": {
        "dimension": "Connectivity",
        "type": "Binary",
        "codes": {
            1: "Smartphone",
            2: "Basic text phone",
            8: "Don't know",
            9: "Refused",
        },
        "direction": "Positive",
        "proposal": "Smartphone access indicator",
        "concern": "Conditional on phone ownership",
    },
    "con12": {
        "dimension": "Connectivity",
        "type": "Ordered categorical",
        "codes": {
            1: "Daily",
            2: "Weekly",
            3: "Monthly",
            4: "Less than once a month",
            7: "Never",
            8: "Don't know",
            9: "Refused",
        },
        "direction": "Positive",
        "proposal": "Ordered frequency indicator; test ordinal vs categorical treatment",
        "concern": "Do not assume equal intervals",
    },
    "account": {
        "dimension": "Financial Access",
        "type": "Binary",
        "codes": {
            1: "Has account",
            0: "No account",
        },
        "direction": "Positive",
        "proposal": "Binary account-access indicator",
        "concern": "Overlaps with account_mob",
    },
    "account_mob": {
        "dimension": "Financial Access",
        "type": "Binary",
        "codes": {
            1: "Used mobile money services",
            0: "Did not use mobile money services",
        },
        "direction": "Positive",
        "proposal": "Binary mobile-money indicator",
        "concern": "Overlaps with account and digital usage",
    },
    "fin2": {
        "dimension": "Financial Access",
        "type": "Binary",
        "codes": {
            1: "Has ATM/debit card",
            2: "No ATM/debit card",
            3: "Don't know",
            4: "Refused",
        },
        "direction": "Positive",
        "proposal": "Binary card-access indicator",
        "concern": "Card access does not necessarily imply active use",
    },
    "anydigpayment": {
        "dimension": "Digital Financial Usage",
        "type": "Binary",
        "codes": {
            1: "Made or received digital payment",
            0: "Did not make or receive digital payment",
        },
        "direction": "Positive",
        "proposal": "Broad digital-payment indicator",
        "concern": "May overlap with individual transaction variables",
    },
    "pay_utilities": {
        "dimension": "Digital Financial Usage",
        "type": "Categorical",
        "codes": {
            1: "Paid through an account",
            2: "Cash only",
            3: "Other method",
            4: "No utility payment",
            5: "Don't know/refused",
        },
        "direction": "Mixed",
        "proposal": "Categorical method; derive account-payment indicator only if approved",
        "concern": "Other method cannot automatically be classified as digital",
    },
    "receive_wages": {
        "dimension": "Digital Financial Usage",
        "type": "Categorical",
        "codes": {
            1: "Received through an account",
            2: "Cash only",
            3: "Other method",
            4: "No wage payment",
            5: "Don't know/refused",
        },
        "direction": "Mixed",
        "proposal": "Categorical method; derive account-receipt indicator only if approved",
        "concern": "No wage payment is not equivalent to cash-only",
    },
    "receive_transfers": {
        "dimension": "Digital Financial Usage",
        "type": "Categorical",
        "codes": {
            1: "Received through an account",
            2: "Cash only",
            3: "Other method",
            4: "No transfer",
            5: "Don't know/refused",
        },
        "direction": "Mixed",
        "proposal": "Categorical method; derive account-receipt indicator only if approved",
        "concern": "No transfer is not equivalent to cash-only",
    },
    "domestic_remittances": {
        "dimension": "Digital Financial Usage",
        "type": "Categorical",
        "codes": {
            1: "Account",
            2: "Other method",
            3: "No remittance",
            4: "Don't know/refused",
        },
        "direction": "Mixed",
        "proposal": "Categorical method; preserve other method separately",
        "concern": "Other method cannot automatically be classified as digital",
    },
    "con18": {
        "dimension": "Digital Safety",
        "type": "Binary",
        "codes": {
            1: "Uses phone lock",
            2: "Does not use phone lock",
            8: "Don't know",
            9: "Refused",
        },
        "direction": "Positive",
        "proposal": "Binary protective-behaviour indicator",
        "concern": "Conditional on phone ownership",
    },
    "con19": {
        "dimension": "Digital Safety",
        "type": "Binary",
        "codes": {
            1: "Can change PIN/password without help",
            2: "Cannot change PIN/password without help",
            8: "Don't know",
            9: "Refused",
        },
        "direction": "Positive",
        "proposal": "Binary digital-control indicator",
        "concern": "Conditional on having a phone lock",
    },
    "con21": {
        "dimension": "Digital Safety",
        "type": "Binary",
        "codes": {
            1: "Received scam call/text asking for money",
            2: "Did not receive scam call/text",
            8: "Don't know",
            9: "Refused",
        },
        "direction": "Reverse",
        "proposal": "Reverse exposure indicator",
        "concern": "Exposure is not proof of unsafe behaviour",
    },
    "con23": {
        "dimension": "Digital Safety",
        "type": "Binary",
        "codes": {
            1: "Received unwanted/offensive messages or media",
            2: "Did not receive unwanted/offensive messages or media",
            8: "Don't know",
            9: "Refused",
        },
        "direction": "Reverse",
        "proposal": "Reverse exposure indicator",
        "concern": "Exposure is not proof of unsafe behaviour",
    },
    "saved": {
        "dimension": "Financial Resilience",
        "type": "Binary",
        "codes": {
            1: "Saved or set aside money",
            0: "Did not save or set aside money",
        },
        "direction": "Positive",
        "proposal": "Binary saving indicator",
        "concern": "Saving behaviour does not capture amount saved",
    },
    "fin24a": {
        "dimension": "Financial Resilience",
        "type": "Ordered categorical",
        "codes": {
            1: "Very difficult",
            2: "Somewhat difficult",
            3: "No difficulty",
            4: "Don't know",
            5: "Refused",
        },
        "direction": "Positive",
        "proposal": "Ordered difficulty indicator",
        "concern": "Conditional emergency-fund source question",
    },
    "fin24b": {
        "dimension": "Financial Resilience",
        "type": "Ordered categorical",
        "codes": {
            1: "Less than two weeks",
            2: "About one month",
            3: "About two months",
            4: "More than two months",
            5: "Don't know",
            6: "Refused",
        },
        "direction": "Reverse",
        "proposal": "Ordered time-to-raise-funds indicator; verify direction",
        "concern": "Longer time may indicate weaker emergency liquidity",
    },
}


DIMENSION_REQUIREMENTS = {
    "Connectivity": 2,
    "Financial Access": 2,
    "Digital Financial Usage": 3,
    "Digital Safety": 2,
    "Financial Resilience": 2,
}


def main():

    if not SOURCE.exists():
        raise FileNotFoundError(
            f"Final cohort not found: {SOURCE}"
        )

    df = pd.read_csv(SOURCE, low_memory=False)

    if "wpid_random" not in df.columns:
        raise ValueError("wpid_random is missing.")

    if df["wpid_random"].duplicated().any():
        raise ValueError("Duplicate respondent IDs found.")

    design_rows = []
    frequency_rows = []

    for variable, meta in FEATURES.items():

        if variable not in df.columns:
            raise ValueError(
                f"Feature missing from cohort: {variable}"
            )

        series = df[variable]

        substantive_codes = [
            code for code, label in meta["codes"].items()
            if label not in [
                "Don't know",
                "Refused",
                "Don't know/refused",
            ]
        ]

        special_codes = [
            code for code, label in meta["codes"].items()
            if label in [
                "Don't know",
                "Refused",
                "Don't know/refused",
            ]
        ]

        substantive_count = int(
            series.isin(substantive_codes).sum()
        )

        special_count = int(
            series.isin(special_codes).sum()
        )

        missing_count = int(series.isna().sum())

        design_rows.append({
            "variable": variable,
            "dimension": meta["dimension"],
            "variable_type": meta["type"],
            "direction": meta["direction"],
            "proposed_treatment": meta["proposal"],
            "methodological_concern": meta["concern"],
            "substantive_count": substantive_count,
            "special_count": special_count,
            "missing_count": missing_count,
            "substantive_percent": round(
                substantive_count / len(df) * 100, 4
            ),
            "decision_status": "PENDING_APPROVAL",
        })

        counts = series.value_counts(dropna=False)

        for code, count in counts.items():

            if pd.isna(code):
                label = "Missing"
            else:
                label = meta["codes"].get(
                    int(code),
                    "UNEXPECTED_CODE"
                )

            frequency_rows.append({
                "variable": variable,
                "code": "MISSING" if pd.isna(code) else code,
                "label": label,
                "count": int(count),
                "percent": round(
                    count / len(df) * 100, 4
                ),
            })

    design = pd.DataFrame(design_rows)
    frequencies = pd.DataFrame(frequency_rows)

    # Dimension-level observed substantive coverage.
    dimension_rows = []

    for dimension, minimum in DIMENSION_REQUIREMENTS.items():

        variables = [
            variable for variable, meta in FEATURES.items()
            if meta["dimension"] == dimension
        ]

        # Count substantive feature responses.
        valid_count = pd.Series(0, index=df.index)

        for variable in variables:

            codes = [
                code for code, label in FEATURES[variable]["codes"].items()
                if label not in [
                    "Don't know",
                    "Refused",
                    "Don't know/refused",
                ]
            ]

            valid_count += df[variable].isin(codes).astype(int)

        dimension_rows.append({
            "dimension": dimension,
            "feature_count": len(variables),
            "minimum_required": minimum,
            "eligible_respondents": int(
                (valid_count >= minimum).sum()
            ),
            "mean_substantive_features": round(
                valid_count.mean(), 4
            ),
        })

    dimension_coverage = pd.DataFrame(dimension_rows)

    # Weight availability and basic checks.
    weight_summary = {
        "weight_column_present": "wgt" in df.columns,
        "weight_non_missing": None,
        "weight_missing": None,
        "weight_min": None,
        "weight_max": None,
        "weight_mean": None,
    }

    if "wgt" in df.columns:

        weights = pd.to_numeric(
            df["wgt"], errors="coerce"
        )

        weight_summary.update({
            "weight_non_missing": int(weights.notna().sum()),
            "weight_missing": int(weights.isna().sum()),
            "weight_min": (
                float(weights.min())
                if weights.notna().any() else None
            ),
            "weight_max": (
                float(weights.max())
                if weights.notna().any() else None
            ),
            "weight_mean": (
                float(weights.mean())
                if weights.notna().any() else None
            ),
            "non_positive_weight_count": int(
                (weights <= 0).sum()
            ),
        })

    design.to_csv(
        OUT / "270_feature_scoring_design_register.csv",
        index=False
    )

    frequencies.to_csv(
        OUT / "271_cohort_response_category_frequencies.csv",
        index=False
    )

    dimension_coverage.to_csv(
        OUT / "272_dimension_substantive_coverage.csv",
        index=False
    )

    summary = {
        "stage": "2O-V",
        "respondents": int(len(df)),
        "economies": int(df["economy"].nunique()),
        "features_reviewed": len(FEATURES),
        "dimensions_reviewed": len(DIMENSION_REQUIREMENTS),
        "weight_summary": weight_summary,
        "scores_calculated": False,
        "recoding_performed": False,
        "imputation_performed": False,
        "scaling_performed": False,
        "model_training_performed": False,
        "decision_status": "PENDING_METHOD_APPROVAL",
    }

    with open(
        OUT / "273_stage2o_v_scoring_design_summary.json",
        "w",
        encoding="utf-8"
    ) as file:
        json.dump(summary, file, indent=4)

    print("\nSTAGE 2O-V COMPLETED")
    print(json.dumps(summary, indent=4))
    print(f"\nReports saved to: {OUT}")


if __name__ == "__main__":
    main()
