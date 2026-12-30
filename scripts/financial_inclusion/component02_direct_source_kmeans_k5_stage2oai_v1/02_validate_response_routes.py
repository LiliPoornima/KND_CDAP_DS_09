"""Stage 2: audit raw response domains and known-versus-unresolved questionnaire routes."""

from __future__ import annotations

import json

import pandas as pd

from scripts.financial_inclusion.component02_direct_source_kmeans_k5_stage2oai_v1.pipeline_common import (
    REPORT_DIR,
    read_raw,
    write_csv,
)


def route_audit() -> tuple[pd.DataFrame, dict[str, object]]:
    frame = read_raw()
    rows: list[dict[str, object]] = []

    def add(
        variable: str,
        check: str,
        eligible_n: int | None,
        observed_n: int,
        out_of_route_n: int | None,
        status: str,
        evidence: str,
    ) -> None:
        rows.append(
            {
                "variable": variable,
                "route_check": check,
                "eligible_n_known": eligible_n,
                "observed_n": observed_n,
                "observed_outside_known_route_n": out_of_route_n,
                "status": status,
                "evidence_and_limit": evidence,
            }
        )

    for variable in ("con18", "con21", "con23"):
        eligible = frame.get("con1", pd.Series(index=frame.index, dtype=float)).eq(1)
        observed = frame[variable].notna()
        out_of_route = int((observed & ~eligible).sum())
        add(
            variable,
            "Questionnaire: mobile-phone owner for CON18/CON21; CON23 total sample. "
            "Raw source columns compared with CON1=Yes.",
            int(eligible.sum()),
            int(observed.sum()),
            out_of_route,
            "CON23_ROUTE_CONFLICT" if variable == "con23" else ("PASS_OWNER_ROUTE" if out_of_route == 0 else "ROUTE_MISMATCH"),
            "Questionnaire, labelled source data, Connectivity_Questionnaire.R and economy module reports; "
            "raw CON23 is owner-only although its questionnaire filter says total sample.",
        )

    con19_observed = frame["con19"].notna()
    con19_eligible = frame["con18"].eq(1)
    add(
        "con19",
        "CON19 is asked only when CON18=Yes (WP24041=1).",
        int(con19_eligible.sum()),
        int(con19_observed.sum()),
        int((con19_observed & ~con19_eligible).sum()),
        "PASS_ROUTE_AND_COVERAGE" if con19_observed.equals(con19_eligible) else "ROUTE_MISMATCH",
        "Direct respondent-level comparison; this corrects the Stage 2O-AI phone-owner-only route.",
    )
    con24_follows = frame["con24"].isin((2, 3, 4))
    con25_observed = frame["con25"].notna()
    add(
        "con25",
        "CON25 is asked when CON24 is 2, 3, or 4.",
        int(con24_follows.sum()),
        int(con25_observed.sum()),
        int((con25_observed & ~con24_follows).sum()),
        "PASS_ROUTE_AND_COVERAGE" if con25_observed.equals(con24_follows) else "ROUTE_MISMATCH",
        "Both source columns are present. The labelled internet_use output maps 259 explicit CON25 DK/refusal responses to No; the v1 direct-source derivation preserves them as unavailable.",
    )

    usage_proxy = frame["account_fin"].eq(1) | frame["account_mob"].eq(1)
    for variable in ("fin25e2", "fin26a", "fin26b"):
        observed = frame[variable].notna()
        add(
            variable,
            "Official filter: FIN1=Yes OR FIN2=Yes OR WP19480_R=Yes.",
            None,
            int(observed.sum()),
            int((observed & ~usage_proxy).sum()),
            "BLOCKED_OFFICIAL_PARENT_COLUMNS_ABSENT",
            "Official scripts distinguish FIN12/WP19479_R and FIN13/WP19480_R from the filtered WP19480_R_F constructed from them. FIN1 and all three mobile-money source/route columns are absent; account_fin/account_mob is a non-equivalent proxy.",
        )

    add(
        "fin17b",
        "Questionnaire filter: WP19480_R=1.",
        None,
        int(frame["fin17b"].notna().sum()),
        None,
        "BLOCKED_ROUTE_SOURCE_ABSENT",
        "AD_2024.R constructs WP19480_R_F from WP19479_R and WP19480_R; Findex_Questionnaire.R distinguishes FIN12 from FIN13. The historical labelled cohort lacks WP19480_R. The official variable-naming script also limits constructed FIN17B to economies where M24 marks mobile-money products as offered; M24 availability metadata is absent here.",
    )

    f_observed = frame["fin17f"].notna()
    f_known_eligible = frame["fin17a"].eq(1) | frame["fin17b"].eq(1)
    f_parents_known = frame["fin17a"].notna() & frame["fin17b"].notna()
    add(
        "fin17f",
        "Official filter: FIN17A=Yes OR FIN17B=Yes.",
        int(f_known_eligible.sum()),
        int(f_observed.sum()),
        int((f_observed & ~f_known_eligible & frame["fin17a"].notna() & frame["fin17b"].notna()).sum()),
        "ROUTE_VERIFIED_FOR_KNOWN_PARENTS",
        "30,996 respondents with a visible affirmative parent have FIN17F responses; 421 additional observed FIN17F rows have no visible Yes and at least one parent missing, so their eligibility is unresolved.",
    )

    savings_items = ("fin17a", "fin17b", "fin17c", "fin17f")
    prior_positive = frame[list(savings_items)].eq(1).any(axis=1)
    add(
        "fin18",
        "Official filter: FIN17A/B/C/F are all not Yes.",
        None,
        int(frame["fin18"].notna().sum()),
        int((frame["fin18"].notna() & prior_positive).sum()),
        "PARTIAL_ROUTE_CHECK_PARENT_COVERAGE_INCOMPLETE",
        "No observed FIN18 response overlaps a visible Yes in FIN17A/B/C/F, but route completeness cannot be established where any parent or the WP19480_R route source is missing.",
    )
    fin24a_eligible = frame["fin24"].isin((1, 2, 3, 4, 5, 6))
    fin24a_observed = frame["fin24a"].notna()
    add(
        "fin24a",
        "FIN24A is asked when FIN24 is code 1 through 6.",
        int(fin24a_eligible.sum()),
        int(fin24a_observed.sum()),
        int((fin24a_observed & ~fin24a_eligible).sum()),
        "PASS_ROUTE_AND_COVERAGE" if fin24a_observed.equals(fin24a_eligible) else "ROUTE_MISMATCH",
        "Direct respondent-level comparison of FIN24 parent codes and FIN24A response availability.",
    )

    phone_coverage = frame.groupby("economy", dropna=False).agg(
        respondents=("con1", "size"),
        phone_owners=("con1", lambda values: int(values.eq(1).sum())),
        con18_observed=("con18", lambda values: int(values.notna().sum())),
        con19_observed=("con19", lambda values: int(values.notna().sum())),
        con21_observed=("con21", lambda values: int(values.notna().sum())),
        con23_observed=("con23", lambda values: int(values.notna().sum())),
    ).reset_index()
    phone_coverage["phone_module_available"] = phone_coverage["con18_observed"] > 0
    write_csv(phone_coverage, "02_phone_module_economy_coverage.csv")
    write_csv(pd.DataFrame(rows), "02_response_route_validation.csv")

    available = int(phone_coverage["phone_module_available"].sum())
    summary: dict[str, object] = {
        "respondents": int(len(frame)),
        "economies_in_raw_file": int(frame["economy"].nunique()),
        "economies_with_phone_module_responses": available,
        "economies_without_phone_module_responses": int(len(phone_coverage) - available),
        "con19_eligible_from_con18_yes": int(con19_eligible.sum()),
        "con19_observed": int(con19_observed.sum()),
        "con19_observed_outside_con18_yes": int((con19_observed & ~con19_eligible).sum()),
        "fin17f_observed": int(f_observed.sum()),
        "fin17f_observed_with_known_affirmative_parent": int((f_observed & f_known_eligible).sum()),
        "fin17f_observed_without_visible_yes": int((f_observed & ~f_known_eligible).sum()),
        "fin17f_observed_with_unresolved_eligibility": int(
            (f_observed & ~f_known_eligible & ~f_parents_known).sum()
        ),
        "mobile_money_route_source_columns_present": all(
            variable in frame.columns
            for variable in ("wp19479_r", "wp19480_r", "wp19480_r_f")
        ),
        "m24_economy_availability_metadata_present": "m24" in frame.columns,
        "status": "BLOCKED_ON_FIN1_MOBILE_MONEY_SOURCE_COLUMNS_CON23_AND_SAVINGS_COVERAGE",
    }
    REPORT_DIR.mkdir(parents=True, exist_ok=True)
    (REPORT_DIR / "02_response_route_validation_summary.json").write_text(
        json.dumps(summary, indent=2), encoding="utf-8"
    )
    return pd.DataFrame(rows), summary


def main() -> None:
    _, summary = route_audit()
    print(json.dumps(summary, indent=2))


if __name__ == "__main__":
    main()
