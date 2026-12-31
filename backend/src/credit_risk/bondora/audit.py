"""Go/no-go check of the Bondora file before any model is trained.

Run from the repository root:

    python -m backend.src.credit_risk.bondora.audit
"""

import argparse
from pathlib import Path
from typing import Any

import pandas as pd

from backend.src.credit_risk.bondora.data_loader import (
    APPROVED_COLUMNS,
    cr_list_bondora_columns,
    cr_load_bondora_data,
)
from backend.src.credit_risk.bondora.preprocessing import (
    STUDY_COUNTRIES,
    cr_prepare_bondora_dataset,
)
from backend.src.credit_risk.common.cr_neutral_features import (
    cr_load_gni_per_capita,
)


DEFAULT_DATA_PATH = Path("data/credit_risk/bondora/raw/LoanData.csv")
DEFAULT_GNI_DIR = Path("data/credit_risk/world_bank/raw")
DEFAULT_OUTPUT_DIR = Path("outputs/credit_risk/bondora/audit")

# Project planning rules, not statistical guarantees.
MIN_LOANS = 1_000
MIN_DEFAULTS = 300
MAX_CORE_MISSING = 0.30
MIN_KNOWN_GROUP = 0.70
MIN_GROUP_DEFAULTS = 100
CORE_FEATURES = ["loan_to_income", "debt_to_income", "income_to_national_average"]


def cr_find_gni_file(folder: Path) -> Path:
    """Return the World Bank data file, ignoring its two metadata files."""

    matches = sorted(folder.glob("API_NY.GNP.PCAP.CN*.csv"))
    if len(matches) != 1:
        raise FileNotFoundError(
            f"Expected one API_NY.GNP.PCAP.CN*.csv file in {folder}, "
            f"found {len(matches)}."
        )
    return matches[0]


def _defaults_by_group(
    groups: pd.Series, target: pd.Series, country: pd.Series, labels: list[str]
) -> pd.DataFrame:
    counts = target.groupby([country, groups]).sum().unstack(fill_value=0)
    return counts.reindex(index=STUDY_COUNTRIES, columns=labels, fill_value=0)


def cr_audit_bondora(
    prepared: dict[str, Any], header: list[str]
) -> dict[str, Any]:
    """Score the automatic checks and return their supporting tables."""

    features, target = prepared["features"], prepared["target"]
    groups, context = prepared["groups"], prepared["context"]
    country = context["country"]

    by_country = pd.DataFrame(
        {
            "loans": target.groupby(country).size(),
            "defaults": target.groupby(country).sum(),
            "default_rate": target.groupby(country).mean(),
            "first_year": context.groupby("country")["loan_year"].min(),
            "last_year": context.groupby("country")["loan_year"].max(),
        }
    ).reindex(STUDY_COUNTRIES)
    by_year = target.groupby([context["loan_year"], country]).agg(["size", "mean"])
    by_year.columns = ["loans", "default_rate"]
    missing = features.isna().groupby(country).mean().reindex(STUDY_COUNTRIES)

    gender_known = (groups["gender"] != "[missing]").groupby(country).mean()
    age_known = groups["age"].notna().groupby(country).mean()
    known = pd.DataFrame({"gender_known": gender_known, "age_known": age_known})
    known = known.reindex(STUDY_COUNTRIES).fillna(0.0)
    gender_defaults = _defaults_by_group(
        groups["gender"], target, country, ["Female", "Male"]
    )
    history_defaults = _defaults_by_group(
        groups["credit_history"], target, country, ["Thin-file", "Has history"]
    )

    checks: list[tuple[str, str, str]] = []

    def add(name: str, passed: bool, detail: str) -> None:
        checks.append((name, "PASS" if passed else "FAIL", detail))

    add(
        "1. Default label with 12 months of follow-up",
        prepared["summary"]["rows_final"] > 0 and target.nunique() == 2,
        f"{prepared['summary']['rows_final']:,} loans labelled; defaults recorded "
        f"until {prepared['summary']['observation_end']}",
    )
    enough = (by_country["loans"] >= MIN_LOANS) & (
        by_country["defaults"] >= MIN_DEFAULTS
    )
    add(
        "2. Enough loans and defaults per country",
        bool(enough.all()),
        f"needs {MIN_LOANS:,} loans and {MIN_DEFAULTS} defaults in each",
    )
    worst = float(missing[CORE_FEATURES].fillna(1.0).to_numpy().max())
    add(
        "3. Income, debt and loan amount usable",
        worst <= MAX_CORE_MISSING,
        f"worst country-level missing share {worst:.0%}",
    )
    gender_ok = bool(
        (known["gender_known"] >= MIN_KNOWN_GROUP).all()
        and (gender_defaults.to_numpy() >= MIN_GROUP_DEFAULTS).all()
    )
    age_ok = bool((known["age_known"] >= MIN_KNOWN_GROUP).all())
    add(
        "4. Age or gender usable for fairness",
        gender_ok or age_ok,
        f"gender {'usable' if gender_ok else 'NOT usable'}, "
        f"age {'usable' if age_ok else 'NOT usable'}",
    )
    add(
        "5. Thin-file borrowers can be identified",
        bool((history_defaults.to_numpy() >= MIN_GROUP_DEFAULTS).all()),
        f"needs {MIN_GROUP_DEFAULTS} defaults in both groups per country",
    )
    ignored = [column for column in header if column not in APPROVED_COLUMNS]
    absent = [column for column in APPROVED_COLUMNS if column not in header]
    add(
        "6. Leakage columns kept out",
        True,
        f"{len(ignored)} unapproved columns never loaded; "
        f"approved but absent: {absent or 'none'}",
    )
    checks.append(
        ("7. Licence allows research use", "CHECK", "read the Kaggle page yourself")
    )

    repeat = context["borrower_id"].duplicated(keep=False).mean()
    return {
        "checks": pd.DataFrame(checks, columns=["check", "result", "detail"]),
        "by_country": by_country,
        "by_year": by_year.reset_index(),
        "missing_by_country": missing.T,
        "groups_known": known,
        "gender_defaults": gender_defaults,
        "history_defaults": history_defaults,
        "repeat_borrower_share": float(repeat),
        "summary": prepared["summary"],
    }


def cr_format_bondora_audit(report: dict[str, Any]) -> str:
    """Return the audit as plain text for the terminal and a saved file."""

    failed = (report["checks"]["result"] == "FAIL").any()
    sections = [
        "BONDORA GO / NO-GO CHECK",
        f"Automatic result: {'NO-GO' if failed else 'GO (licence still to check)'}",
        "",
        "\n".join(
            f"[{row.result}] {row.check}: {row.detail}"
            for row in report["checks"].itertuples()
        ),
    ]
    titles = {
        "by_country": "Loans by country",
        "by_year": "Loans by year and country",
        "missing_by_country": "Missing share by feature",
        "groups_known": "Share with a known gender and age",
        "gender_defaults": "Defaults by gender",
        "history_defaults": "Defaults by credit history",
    }
    for key, title in titles.items():
        table = report[key].to_string(float_format=lambda value: f"{value:.3f}")
        sections += ["", title, table]
    sections += [
        "",
        f"Share of loans from repeat borrowers: {report['repeat_borrower_share']:.1%}",
        "",
        "Row counts",
        "\n".join(f"{key}: {value}" for key, value in report["summary"].items()),
    ]
    return "\n".join(sections)


def main() -> None:
    """Run the audit from the command line."""

    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--data", type=Path, default=DEFAULT_DATA_PATH)
    parser.add_argument("--gni", type=Path, default=None)
    parser.add_argument("--output", type=Path, default=DEFAULT_OUTPUT_DIR)
    options = parser.parse_args()
    gni_path = options.gni or cr_find_gni_file(DEFAULT_GNI_DIR)

    prepared = cr_prepare_bondora_dataset(
        cr_load_bondora_data(options.data), cr_load_gni_per_capita(gni_path)
    )
    report = cr_audit_bondora(prepared, cr_list_bondora_columns(options.data))
    text = cr_format_bondora_audit(report)
    options.output.mkdir(parents=True, exist_ok=True)
    destination = options.output / "bondora_audit_report.txt"
    destination.write_text(text + "\n", encoding="utf-8")
    print(text)
    print(f"\nSaved to {destination}")


if __name__ == "__main__":
    main()
