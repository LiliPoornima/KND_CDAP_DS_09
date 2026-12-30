"""Stage 1: check source columns, response domains, and current cohort coverage."""

from __future__ import annotations

import json

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.assessment import (
    QUESTION_CODE_DOMAINS,
)
from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    REPORT_DIR,
    read_raw,
    write_csv,
)


SOURCE_COLUMNS = tuple(QUESTION_CODE_DOMAINS)
FEATURE_COLUMNS = (
    "internet_use",
    "saved",
    "fin25e2",
    "fin26a",
    "fin26b",
    "con18",
    "con19",
    "con21",
    "con23",
    "fin24a",
    "fin24b",
)
MOBILE_MONEY_ROUTE_FIELDS = {
    "wp19479_r": "Official R script uses as FIN12 source response.",
    "wp19480_r": "Official R script uses as FIN13 and as the downstream route flag.",
    "wp19480_r_f": "Official R script constructs this filtered output from WP19479_R and WP19480_R; do not treat it as a direct route response.",
    "m24": "Official variable-naming script uses this economy-level mobile-money availability marker when constructing FIN17B.",
}


def validate_source_questions() -> tuple[pd.DataFrame, dict[str, object]]:
    frame = read_raw()
    rows: list[dict[str, object]] = []
    for variable in dict.fromkeys((*SOURCE_COLUMNS, *FEATURE_COLUMNS, "economy", "year")):
        present = variable in frame.columns
        source_codes = QUESTION_CODE_DOMAINS.get(variable)
        if present:
            series = frame[variable]
            observed = series.notna()
            invalid = int((observed & ~series.isin(source_codes)).sum()) if source_codes else 0
            rows.append(
                {
                    "variable": variable,
                    "source_kind": (
                        MOBILE_MONEY_ROUTE_FIELDS.get(variable, "direct response")
                        if source_codes
                        else "labelled output or metadata"
                    ),
                    "column_present": True,
                    "respondent_n": len(frame),
                    "observed_n": int(observed.sum()),
                    "missing_n": int((~observed).sum()),
                    "missing_percent": round(float((~observed).mean() * 100), 4),
                    "invalid_codes_n": invalid,
                    "valid_response_codes": "|".join(map(str, source_codes)) if source_codes else "",
                    "status": "PASS" if invalid == 0 else "INVALID_RESPONSE_CODES",
                }
            )
        else:
            rows.append(
                {
                    "variable": variable,
                    "source_kind": (
                        MOBILE_MONEY_ROUTE_FIELDS.get(variable, "direct response")
                        if source_codes
                        else "labelled output or metadata"
                    ),
                    "column_present": False,
                    "respondent_n": len(frame),
                    "observed_n": None,
                    "missing_n": None,
                    "missing_percent": None,
                    "invalid_codes_n": None,
                    "valid_response_codes": "|".join(map(str, source_codes)) if source_codes else "",
                    "status": "SOURCE_COLUMN_ABSENT",
                }
            )
    for variable, evidence in MOBILE_MONEY_ROUTE_FIELDS.items():
        if variable in QUESTION_CODE_DOMAINS:
            continue
        present = variable in frame.columns
        rows.append(
            {
                "variable": variable,
                "source_kind": evidence,
                "column_present": present,
                "respondent_n": len(frame),
                "observed_n": int(frame[variable].notna().sum()) if present else None,
                "missing_n": int(frame[variable].isna().sum()) if present else None,
                "missing_percent": (
                    round(float(frame[variable].isna().mean() * 100), 4)
                    if present
                    else None
                ),
                "invalid_codes_n": None,
                "valid_response_codes": "1|2|3|4",
                "status": "PRESENT_ALIAS_REQUIRES_VERIFICATION" if present else "SOURCE_COLUMN_ABSENT",
            }
        )
    inventory = pd.DataFrame(rows)
    write_csv(inventory, "01_source_question_validation.csv")

    expected_source = set(SOURCE_COLUMNS)
    missing_mobile_sources = set(MOBILE_MONEY_ROUTE_FIELDS) - {"m24"}
    missing_source = sorted(
        (expected_source - set(frame.columns))
        | (missing_mobile_sources - set(frame.columns))
    )
    c24_yes = frame["con24"].eq(1) if "con24" in frame else pd.Series(False, index=frame.index)
    c24_follow = frame["con24"].isin((2, 3, 4)) if "con24" in frame else pd.Series(False, index=frame.index)
    c25_valid = frame["con25"].isin((1, 2)) if "con25" in frame else pd.Series(False, index=frame.index)
    strict_internet_use = pd.Series(float("nan"), index=frame.index)
    strict_internet_use.loc[c24_yes] = 1.0
    if "con25" in frame:
        derivable = c24_follow & c25_valid
        strict_internet_use.loc[derivable] = frame.loc[derivable, "con25"].eq(1).astype(float)
    internet_summary = {
        "con24_observed_n": int(frame["con24"].notna().sum()) if "con24" in frame else None,
        "con25_route_eligible_n": int(c24_follow.sum()),
        "con25_observed_n": int(frame["con25"].notna().sum()) if "con25" in frame else None,
        "con25_non_substantive_dk_refused_n": int(frame["con25"].isin((8, 9)).sum()) if "con25" in frame else None,
        "strict_source_derivable_internet_use_n": int(strict_internet_use.notna().sum()),
        "strict_source_unavailable_n": int(strict_internet_use.isna().sum()),
        "published_internet_use_n": int(frame["internet_use"].notna().sum()) if "internet_use" in frame else None,
        "published_no_for_strictly_unavailable_n": (
            int((strict_internet_use.isna() & frame["internet_use"].eq(0)).sum())
            if "internet_use" in frame
            else None
        ),
        "strict_value_mismatches_where_derivable_n": (
            int((strict_internet_use.notna() & strict_internet_use.ne(frame["internet_use"])).sum())
            if "internet_use" in frame
            else None
        ),
    }
    summary: dict[str, object] = {
        "research_version": "component02_direct_source_kmeans_k5_stage2oai_v1",
        "raw_file_rows": int(len(frame)),
        "raw_file_columns": int(frame.shape[1]),
        "economies": int(frame["economy"].nunique()) if "economy" in frame else None,
        "survey_years": sorted(frame["year"].dropna().unique().tolist()) if "year" in frame else [],
        "source_columns_absent": missing_source,
        "economy_wave_metadata_absent": ["m24"] if "m24" not in frame.columns else [],
        "con24_present": "con24" in frame.columns,
        "con25_present": "con25" in frame.columns,
        "mobile_money_route_source_fields": {
            variable: {
                "present": variable in frame.columns,
                "evidence": evidence,
            }
            for variable, evidence in MOBILE_MONEY_ROUTE_FIELDS.items()
        },
        "internet_use_source_reconciliation": internet_summary,
        "status": "BLOCKED_SOURCE_FIELDS_ABSENT" if missing_source else "SOURCE_COLUMNS_PRESENT",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "01_source_question_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return inventory, summary


def main() -> None:
    _, summary = validate_source_questions()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
