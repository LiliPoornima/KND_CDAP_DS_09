"""Build the Component 1 dataset from the Home Credit 2024 Kaggle archive.

The archive "Home Credit - Credit Risk Model Stability" holds 1,526,659
applications decided between January 2019 and October 2020, and linked
tables of past records. This module turns them into one row per
application, with features grouped into five behavioural data types:

* credit bureau records   (``BUREAU_``)
* previous applications   (``PREVIOUS_``)
* instalment payments     (``PAYMENT_``) - the lender's own payment records
* tax registry            (``TAX_``)     - employer tax deductions
* bank accounts           (``ACCOUNT_``) - deposits and debit cards

Everything else (the loan, income and applicant details) starts with
``APP_``. A thin-file applicant has no credit bureau loan record.

Dates become days relative to the decision date (negative = before it).
Past-event dates that fall after the decision are set to unknown, and linked
records dated after the decision are dropped, except in the tax registry,
whose dates mark when the registry was checked. Each data type has a
``<TYPE>HAS_RECORD`` flag; counts and sums are 0 when there is no record.

The split is by time: weeks 32-52 train, 53-60 validation, 61-91 test.
Weeks 0-31 are not used: before week 20 bureau records were not fully
collected (so many "thin-file" applicants were a data gap), and the
lender's payment fields start in week 32. Age and gender are saved
separately for the fairness audit, never as features.

Run from the repository root (about 20-40 minutes):

    python -m backend.src.credit_risk.home_credit_2024.data_loader
"""

import argparse
import io
import re
import zipfile
from pathlib import Path
from typing import Iterator

import numpy as np
import pandas as pd
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq


RAW_DIR = Path("data/credit_risk/home_credit_2024/raw")
ARCHIVE = RAW_DIR / "home-credit-credit-risk-model-stability.zip"
PROCESSED_DIR = Path("data/credit_risk/home_credit_2024/processed")
TRAIN_FIRST_WEEK = 32
TRAIN_LAST_WEEK = 52
VALIDATION_LAST_WEEK = 60
TARGET = "TARGET"
# The archive's code for a missing masked category.
MISSING_CODE = "a55475b1"
MAX_CATEGORIES = 200

DATA_TYPE_PREFIXES = {
    "credit bureau records": "BUREAU_",
    "previous applications": "PREVIOUS_",
    "instalment payments": "PAYMENT_",
    "tax registry": "TAX_",
    "bank accounts": "ACCOUNT_",
}
APPLICATION_PREFIX = "APP_"

# Columns of the main table (static_0), by data type.
STATIC_APPLICATION = [
    "annuity_780A", "annuitynextmonth_57A", "applicationcnt_361L", "applicationscnt_1086L",
    "applicationscnt_464L", "applicationscnt_629L", "applicationscnt_867L", "bankacctype_710L",
    "cardtype_51L", "clientscnt12m_3712952L", "clientscnt3m_3712950L", "clientscnt6m_3712949L",
    "clientscnt_100L", "clientscnt_1022L", "clientscnt_1071L", "clientscnt_1130L",
    "clientscnt_136L", "clientscnt_157L", "clientscnt_257L", "clientscnt_304L", "clientscnt_360L",
    "clientscnt_493L", "clientscnt_533L", "clientscnt_887L", "clientscnt_946L", "credamount_770A",
    "credtype_322L", "datefirstoffer_1144D", "disbursedcredamount_1113A", "disbursementtype_67L",
    "downpmt_116A", "eir_270L", "equalitydataagreement_891L", "equalityempfrom_62L",
    "firstclxcampaign_1125D", "firstdatedue_489D", "homephncnt_628L", "inittransactionamount_650A",
    "inittransactioncode_186L", "interestrate_311L", "interestrategrace_34L", "isbidproduct_1095L",
    "isbidproductrequest_292L", "isdebitcard_729L", "maininc_215A", "mastercontrelectronic_519L",
    "mastercontrexist_109L", "maxannuity_4075009A", "mobilephncnt_593L", "monthsannuity_845L",
    "numinstls_657L", "paytype1st_925L", "paytype_783L", "posfpd10lastmonth_333P",
    "posfpd30lastmonth_3976960P", "posfstqpd30lastmonth_3976962P", "price_1097A",
    "sellerplacecnt_915L", "sellerplacescnt_216L", "twobodfilling_608L", "typesuite_864L",
    "validfrom_1069D",
]
STATIC_PREVIOUS = [
    "applications30d_658L", "avglnamtstart24m_4525187A", "lastactivateddate_801D",
    "lastapplicationdate_877D", "lastapprcommoditycat_1041M", "lastapprcommoditytypec_5251766M",
    "lastapprcredamount_781A", "lastapprdate_640D", "lastcancelreason_561M",
    "lastdependentsnum_448L", "lastotherinc_902A", "lastotherlnsexpense_631A",
    "lastrejectcommoditycat_161M", "lastrejectcommodtypec_5251769M", "lastrejectcredamount_222A",
    "lastrejectdate_50D", "lastrejectreason_759M", "lastrejectreasonclient_4145040M",
    "lastst_736L", "maxannuity_159A", "maxlnamtstart6m_4525199A", "numactivecreds_622L",
    "numactivecredschannel_414L", "numactiverelcontr_750L", "numcontrs3months_479L",
    "numnotactivated_1143L", "numpmtchanneldd_318L", "numrejects9m_859L", "opencred_647L",
]
STATIC_PAYMENT = [
    "actualdpdtolerance_344P", "amtinstpaidbefduel24m_4187115A", "avgdbddpdlast24m_3658932P",
    "avgdbddpdlast3m_4187120P", "avgdbdtollast24m_4525197P", "avgdpdtolclosure24_3658938P",
    "avginstallast24m_3658937A", "avgmaxdpdlast9m_3716943P", "avgoutstandbalancel6m_4187114A",
    "avgpmtlast12m_4525200A", "cntincpaycont9m_3716944L", "cntpmts24_3658933L",
    "commnoinclast6m_3546845L", "currdebt_22A", "currdebtcredtyperange_828A",
    "datelastinstal40dpd_247D", "datelastunpaid_3546854D", "daysoverduetolerancedd_3976961L",
    "deferredmnthsnum_166L", "dtlastpmtallstes_4499206D", "lastdelinqdate_224D",
    "lastrepayingdate_696D", "maxdbddpdlast1m_3658939P", "maxdbddpdtollast12m_3658940P",
    "maxdbddpdtollast6m_4187119P", "maxdebt4_972A", "maxdpdfrom6mto36m_3546853P",
    "maxdpdinstldate_3546855D", "maxdpdinstlnum_3546846P", "maxdpdlast12m_727P",
    "maxdpdlast24m_143P", "maxdpdlast3m_392P", "maxdpdlast6m_474P", "maxdpdlast9m_1059P",
    "maxdpdtolerance_374P", "maxinstallast24m_3658928A", "maxoutstandbalancel12m_4187113A",
    "maxpmtlast3m_4525190A", "mindbddpdlast24m_3658935P", "mindbdtollast24m_4525191P",
    "numincomingpmts_3546848L", "numinstlallpaidearly3d_817L", "numinstlsallpaid_934L",
    "numinstlswithdpd10_728L", "numinstlswithdpd5_4187116L", "numinstlswithoutdpd_562L",
    "numinstmatpaidtearly2d_4499204L", "numinstpaid_4499208L", "numinstpaidearly3d_3546850L",
    "numinstpaidearly3dest_4493216L", "numinstpaidearly5d_1087L", "numinstpaidearly5dest_4493211L",
    "numinstpaidearly5dobd_4499205L", "numinstpaidearly_338L", "numinstpaidearlyest_4493214L",
    "numinstpaidlastcontr_4325080L", "numinstpaidlate1d_3546852L", "numinstregularpaid_973L",
    "numinstregularpaidest_4493210L", "numinsttopaygr_769L", "numinsttopaygrest_4493213L",
    "numinstunpaidmax_3546851L", "numinstunpaidmaxest_4493212L", "payvacationpostpone_4187118D",
    "pctinstlsallpaidearl3d_427L", "pctinstlsallpaidlat10d_839L", "pctinstlsallpaidlate1d_3546856L",
    "pctinstlsallpaidlate4d_3546849L", "pctinstlsallpaidlate6d_3546844L",
    "sumoutstandtotal_3546847A", "sumoutstandtotalest_4493215A", "totaldebt_9A",
    "totalsettled_863A", "totinstallast1m_4525188A",
]
# A payment record exists when any of these counts is above 0. (The fields
# are filled in, often with 0, even for applicants with no payments.)
PAYMENT_RECORD_COLUMNS = ["numinstpaid_4499208L", "numinstlsallpaid_934L", "cntpmts24_3658933L"]
# Dates of future events, which may lie after the decision.
FUTURE_DATES = {"firstdatedue_489D"}
# Columns of the credit-bureau summary table (static_cb_0), by data type.
CB_BUREAU = [
    "contractssum_5085716L", "days120_123L", "days180_256L", "days30_165L", "days360_512L",
    "days90_310L", "description_5085714M", "firstquarter_103L", "secondquarter_766L",
    "thirdquarter_1082L", "fourthquarter_440L", "for3years_128L", "for3years_504L",
    "for3years_584L", "formonth_118L", "formonth_206L", "formonth_535L", "forquarter_1017L",
    "forquarter_462L", "forquarter_634L", "fortoday_1092L", "forweek_1077L", "forweek_528L",
    "forweek_601L", "foryear_618L", "foryear_818L", "foryear_850L", "numberofqueries_373L",
    "riskassesment_940T",
]
# Tax deduction summaries come from different sources in different periods,
# so they are combined into one value each (first source that has one).
CB_TAX_COMBINED = {
    "TAX_SUMMARY_MEAN_AMOUNT": ["pmtaverage_3A", "pmtaverage_4527227A", "pmtaverage_4955615A"],
    "TAX_SUMMARY_COUNT": ["pmtcount_693L", "pmtcount_4527229L", "pmtcount_4955617L", "pmtscount_423L"],
}
CB_TAX = [column for columns in CB_TAX_COMBINED.values() for column in columns]
CB_APPLICATION = ["education_1103M", "education_88M", "maritalst_385M", "maritalst_893M"]
CB_BIRTH = ["birthdate_574D", "dateofbirth_337D"]
# The applicant's own row of the person table (num_group1 == 0).
PERSON_APPLICATION = [
    "childnum_185L", "education_927M", "empl_employedfrom_271D", "empl_employedtotal_800L",
    "empl_industry_691L", "familystate_447L", "housetype_905L", "housingtype_772L",
    "incometype_1044T", "mainoccupationinc_384A", "maritalst_703L", "safeguarantyflag_411L",
    "type_25L", "language1_981M",
]
# A short set of application fields an officer can enter: the form model and
# the "application only" scenario.
APPLICATION_ONLY = [
    "APP_credamount_770A", "APP_annuity_780A", "APP_numinstls_657L", "APP_maininc_215A",
    "APP_mainoccupationinc_384A", "APP_downpmt_116A", "APP_price_1097A", "APP_eir_270L",
    "APP_credtype_322L", "APP_disbursementtype_67L", "APP_inittransactioncode_186L",
    "APP_isbidproduct_1095L", "APP_education_927M", "APP_empl_employedfrom_271D",
    "APP_incometype_1044T", "APP_familystate_447L",
]


class Cr24Archive:
    """Read the training tables straight from the Kaggle zip."""

    def __init__(self, path: Path):
        self.zip = zipfile.ZipFile(path)
        self.names = sorted(
            n for n in self.zip.namelist()
            if n.startswith("parquet_files/train/") and n.endswith(".parquet")
        )

    def parts(self, table: str) -> list[str]:
        pattern = re.compile(rf"parquet_files/train/train_{table}(_\d+)?\.parquet")
        found = [n for n in self.names if pattern.fullmatch(n)]
        if not found:
            raise FileNotFoundError(f"No table '{table}' in the archive.")
        return found

    def read(self, table: str, columns: list[str] | None = None) -> Iterator[pa.Table]:
        """Yield each part of a table; a requested column it lacks is added as empty."""
        for name in self.parts(table):
            data = io.BytesIO(self.zip.read(name))
            schema = pq.read_schema(data)
            if columns is None:
                yield pq.read_table(data)
                continue
            part = pq.read_table(data, columns=[c for c in columns if c in schema.names])
            for column in columns:
                if column not in part.column_names:
                    part = part.append_column(column, pa.nulls(len(part), pa.float64()))
            yield part.select(columns)

    def frame(self, table: str, columns: list[str] | None = None) -> pd.DataFrame:
        return pd.concat(
            [part.to_pandas() for part in self.read(table, columns)], ignore_index=True
        )


def _days(values: pd.Series, decision: pd.Series) -> pd.Series:
    """Days from the decision date to a date (negative means before it)."""
    dates = pd.to_datetime(values, format="%Y-%m-%d", errors="coerce")
    return (dates - decision).dt.days.astype("float32")


def _decision_for(frame: pd.DataFrame, base: pd.DataFrame) -> pd.Series:
    return frame["case_id"].map(base["decision"])


def _clean_static(
    frame: pd.DataFrame, columns: list[str], prefix: str, decision: pd.Series
) -> pd.DataFrame:
    """Rename one-row-per-application columns, with dates as days."""
    out = {}
    for column in columns:
        if column not in frame:
            continue
        values = frame[column]
        if column.endswith("D"):
            values = _days(values, decision)
            if column not in FUTURE_DATES:
                values = values.mask(values > 0)
        elif values.dtype == bool or values.dtype == object and set(
            values.dropna().unique()
        ) <= {True, False}:
            values = values.astype("float32")
        elif values.dtype == object:
            values = values.replace(MISSING_CODE, np.nan)
        else:
            values = values.astype("float32")
        out[f"{prefix}{column}"] = values
    return pd.DataFrame(out, index=frame.index)


def cr24_base(archive: Cr24Archive) -> pd.DataFrame:
    base = archive.frame("base").set_index("case_id").sort_index()
    base["decision"] = pd.to_datetime(base.pop("date_decision"))
    return base.rename(columns={"target": TARGET})


def cr24_static(archive: Cr24Archive, base: pd.DataFrame) -> pd.DataFrame:
    columns = ["case_id", *STATIC_APPLICATION, *STATIC_PREVIOUS, *STATIC_PAYMENT]
    static = archive.frame("static_0", columns).set_index("case_id").reindex(base.index)
    decision = base["decision"]
    parts = [
        _clean_static(static, STATIC_APPLICATION, APPLICATION_PREFIX, decision),
        _clean_static(static, STATIC_PREVIOUS, "PREVIOUS_", decision),
        _clean_static(static, STATIC_PAYMENT, "PAYMENT_", decision),
    ]
    flag = (static[PAYMENT_RECORD_COLUMNS] > 0).any(axis=1).astype("float32")
    parts.append(pd.DataFrame({"PAYMENT_HAS_RECORD": flag}))
    return pd.concat(parts, axis=1)


def cr24_static_cb(archive: Cr24Archive, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.Series]:
    columns = ["case_id", *CB_BUREAU, *CB_TAX, *CB_APPLICATION, *CB_BIRTH]
    cb = archive.frame("static_cb_0", columns).set_index("case_id").reindex(base.index)
    decision = base["decision"]
    features = pd.concat(
        [
            _clean_static(cb, CB_BUREAU, "BUREAU_", decision),
            _clean_static(cb, CB_APPLICATION, APPLICATION_PREFIX, decision),
        ],
        axis=1,
    )
    for name, columns in CB_TAX_COMBINED.items():
        features[name] = cb[columns].astype(float).bfill(axis=1).iloc[:, 0].astype("float32")
    birth = pd.to_datetime(cb["dateofbirth_337D"], errors="coerce").fillna(
        pd.to_datetime(cb["birthdate_574D"], errors="coerce")
    )
    return features, birth


def cr24_person(archive: Cr24Archive, base: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """The applicant's own row, plus how many other people are listed."""
    columns = ["case_id", "num_group1", "birth_259D", "sex_738L", *PERSON_APPLICATION]
    rows, counts = [], []
    for part in archive.read("person_1", columns):
        frame = part.to_pandas()
        counts.append(frame.groupby("case_id").size())
        rows.append(frame[frame["num_group1"] == 0])
    person = pd.concat(rows).drop_duplicates("case_id").set_index("case_id").reindex(base.index)
    features = _clean_static(person, PERSON_APPLICATION, APPLICATION_PREFIX, base["decision"])
    features["APP_PERSON_COUNT"] = (
        pd.concat(counts).reindex(base.index).fillna(0).astype("float32")
    )
    audit = pd.DataFrame(
        {
            "birth": pd.to_datetime(person["birth_259D"], errors="coerce"),
            "CODE_GENDER": person["sex_738L"],
        },
        index=base.index,
    )
    return features, audit


def _aggregate(frame: pd.DataFrame, rules: dict[str, tuple[str, str]]) -> pd.DataFrame:
    """Group by case_id with named (column, function) rules."""
    return frame.groupby("case_id").agg(**{k: v for k, v in rules.items()})


def cr24_bureau(archive: Cr24Archive, base: pd.DataFrame) -> pd.DataFrame:
    """Credit bureau loan records (tables a_1, a_2, b_1, b_2)."""
    a1_columns = [
        "case_id", "outstandingamount_362A", "overdueamount_659A", "debtoutstand_525A",
        "debtoverdue_47A", "credlmt_935A", "instlamount_768A", "dpdmax_139P", "dpdmax_757P",
        "overdueamountmax_155A", "overdueamountmax_35A", "numberofoverdueinstls_725L",
        "numberofoverdueinstls_834L", "nominalrate_281L", "prolongationcount_599L",
        "prolongationcount_1120L", "dateofcredend_289D", "dateofcredend_353D",
        "dateofrealrepmt_138D", "dateofcredstart_739D", "numberofinstls_320L",
        "numberofinstls_229L", "totalamount_6A",
    ]
    pieces = []
    for part in archive.read("credit_bureau_a_1", a1_columns):
        f = part.to_pandas()
        decision = _decision_for(f, base)
        f["active"] = (
            f["dateofcredend_289D"].notna() | f["numberofinstls_320L"].notna()
            | f["outstandingamount_362A"].notna()
        ).astype(float)
        f["closed"] = (
            f["dateofcredend_353D"].notna() | f["dateofrealrepmt_138D"].notna()
            | f["numberofinstls_229L"].notna()
        ).astype(float)
        f["closed_days"] = _days(f["dateofrealrepmt_138D"], decision)
        f["start_days"] = _days(f["dateofcredstart_739D"], decision)
        f["end_days"] = _days(f["dateofcredend_289D"], decision)
        f["prolongations"] = f[["prolongationcount_599L", "prolongationcount_1120L"]].sum(axis=1)
        pieces.append(
            _aggregate(
                f,
                {
                    "BUREAU_CONTRACT_COUNT": ("active", "size"),
                    "BUREAU_ACTIVE_COUNT": ("active", "sum"),
                    "BUREAU_CLOSED_COUNT": ("closed", "sum"),
                    "BUREAU_ACTIVE_OUTSTANDING": ("outstandingamount_362A", "sum"),
                    "BUREAU_ACTIVE_OVERDUE": ("overdueamount_659A", "sum"),
                    "BUREAU_ACTIVE_DEBT": ("debtoutstand_525A", "sum"),
                    "BUREAU_ACTIVE_DEBT_OVERDUE": ("debtoverdue_47A", "sum"),
                    "BUREAU_ACTIVE_CREDIT_LIMIT": ("credlmt_935A", "sum"),
                    "BUREAU_ACTIVE_INSTALMENT": ("instlamount_768A", "sum"),
                    "BUREAU_CLOSED_TOTAL_AMOUNT": ("totalamount_6A", "sum"),
                    "BUREAU_PROLONGATIONS": ("prolongations", "sum"),
                    "BUREAU_ACTIVE_MAX_DPD": ("dpdmax_139P", "max"),
                    "BUREAU_CLOSED_MAX_DPD": ("dpdmax_757P", "max"),
                    "BUREAU_ACTIVE_MAX_OVERDUE": ("overdueamountmax_155A", "max"),
                    "BUREAU_CLOSED_MAX_OVERDUE": ("overdueamountmax_35A", "max"),
                    "BUREAU_ACTIVE_OVERDUE_INSTALMENTS": ("numberofoverdueinstls_725L", "max"),
                    "BUREAU_CLOSED_OVERDUE_INSTALMENTS": ("numberofoverdueinstls_834L", "max"),
                    "BUREAU_ACTIVE_MEAN_RATE": ("nominalrate_281L", "mean"),
                    "BUREAU_DAYS_SINCE_LAST_CLOSED": ("closed_days", "max"),
                    "BUREAU_DAYS_SINCE_FIRST_START": ("start_days", "min"),
                    "BUREAU_DAYS_TO_LAST_ACTIVE_END": ("end_days", "max"),
                },
            )
        )
    a1 = pd.concat(pieces)

    # Monthly payment history: 188 million rows, so aggregate with pyarrow.
    history = []
    for part in archive.read(
        "credit_bureau_a_2",
        ["case_id", "pmts_dpd_1073P", "pmts_dpd_303P", "pmts_overdue_1140A", "pmts_overdue_1152A"],
    ):
        dpd = pc.coalesce(part["pmts_dpd_1073P"], part["pmts_dpd_303P"])
        overdue = pc.coalesce(part["pmts_overdue_1140A"], part["pmts_overdue_1152A"])
        table = pa.table(
            {
                "case_id": part["case_id"],
                "dpd": dpd,
                "late": pc.cast(pc.greater(dpd, 0), pa.float64()),
                "overdue": overdue,
                "row": pa.array(np.ones(len(part), dtype=np.float64)),
            }
        )
        grouped = table.group_by("case_id").aggregate(
            [("dpd", "count"), ("late", "sum"), ("dpd", "max"), ("overdue", "sum"),
             ("row", "sum")]
        ).to_pandas()
        history.append(grouped)
    a2 = pd.concat(history).set_index("case_id").rename(
        columns={
            "dpd_count": "BUREAU_PAYMENT_MONTHS",
            "late_sum": "BUREAU_LATE_MONTHS",
            "dpd_max": "BUREAU_PAYMENT_MAX_DPD",
            "overdue_sum": "BUREAU_PAYMENT_OVERDUE_TOTAL",
            "row_sum": "a2_rows",
        }
    )

    b1 = _aggregate(
        archive.frame(
            "credit_bureau_b_1",
            ["case_id", "amount_1115A", "debtvalue_227A", "debtpastduevalue_732A",
             "dpdmax_851P", "pmtdaysoverdue_1135P"],
        ),
        {
            "BUREAU_B_CONTRACT_COUNT": ("amount_1115A", "size"),
            "BUREAU_B_AMOUNT": ("amount_1115A", "sum"),
            "BUREAU_B_DEBT": ("debtvalue_227A", "sum"),
            "BUREAU_B_DEBT_PAST_DUE": ("debtpastduevalue_732A", "sum"),
            "BUREAU_B_MAX_DPD": ("dpdmax_851P", "max"),
            "BUREAU_B_DAYS_OVERDUE": ("pmtdaysoverdue_1135P", "max"),
        },
    )
    b2_ids = pd.Index(archive.frame("credit_bureau_b_2", ["case_id"])["case_id"].unique())

    out = pd.concat([a1, a2, b1], axis=1).reindex(base.index)
    has = (
        out[["BUREAU_CONTRACT_COUNT", "a2_rows", "BUREAU_B_CONTRACT_COUNT"]].notna().any(axis=1)
        | base.index.isin(b2_ids)
    )
    out = out.drop(columns="a2_rows")
    with np.errstate(invalid="ignore", divide="ignore"):
        out["BUREAU_ACTIVE_OVERDUE_SHARE"] = (
            out["BUREAU_ACTIVE_DEBT_OVERDUE"] / out["BUREAU_ACTIVE_DEBT"]
        ).replace([np.inf, -np.inf], np.nan)
        out["BUREAU_LATE_SHARE"] = out["BUREAU_LATE_MONTHS"] / out["BUREAU_PAYMENT_MONTHS"]
    out["BUREAU_HAS_RECORD"] = has.astype("float32")
    return _fill_counts(out, has, ("COUNT", "MONTHS", "_ACTIVE_OUTSTANDING", "_ACTIVE_OVERDUE",
                                   "_DEBT", "_CREDIT_LIMIT", "_INSTALMENT", "_TOTAL",
                                   "PROLONGATIONS", "_AMOUNT"))


def _fill_counts(frame: pd.DataFrame, has: pd.Series, markers: tuple[str, ...]) -> pd.DataFrame:
    """Counts and sums are 0 for applicants with no record of this type."""
    for column in frame:
        if any(marker in column for marker in markers) and "SHARE" not in column:
            frame.loc[~has, column] = 0.0
    return frame.astype("float32")


def cr24_previous(archive: Cr24Archive, base: pd.DataFrame) -> pd.DataFrame:
    """Previous applications at the lender (applprev_1)."""
    columns = [
        "case_id", "actualdpd_943P", "annuity_853A", "credamount_590A", "credacc_credlmt_575A",
        "creationdate_885D", "currdebt_94A", "outstandingdebt_522A", "maxdpdtolerance_577P",
        "mainoccupationinc_437A", "pmtnum_8L", "tenor_203L", "status_219L", "rejectreason_755M",
        "cancelreason_3545846M", "dtlastpmtallstes_3545839D",
    ]
    pieces = []
    for part in archive.read("applprev_1", columns):
        f = part.to_pandas()
        decision = _decision_for(f, base)
        f["created_days"] = _days(f["creationdate_885D"], decision)
        f = f[~(f["created_days"] > 0)]
        f["last_payment_days"] = _days(f["dtlastpmtallstes_3545839D"], decision)
        f["rejected"] = f["rejectreason_755M"].notna() & (f["rejectreason_755M"] != MISSING_CODE)
        f["cancelled"] = f["cancelreason_3545846M"].notna() & (
            f["cancelreason_3545846M"] != MISSING_CODE
        )
        f["card"] = f["credacc_credlmt_575A"].fillna(0) > 0
        for status in ("A", "D", "K", "T"):
            f[f"status_{status}"] = f["status_219L"] == status
        pieces.append(
            _aggregate(
                f.astype({c: float for c in ("rejected", "cancelled", "card",
                                             "status_A", "status_D", "status_K", "status_T")}),
                {
                    "PREVIOUS_APPLICATION_COUNT": ("rejected", "size"),
                    "PREVIOUS_REJECTED_COUNT": ("rejected", "sum"),
                    "PREVIOUS_CANCELLED_COUNT": ("cancelled", "sum"),
                    "PREVIOUS_CARD_COUNT": ("card", "sum"),
                    "PREVIOUS_STATUS_A_COUNT": ("status_A", "sum"),
                    "PREVIOUS_STATUS_D_COUNT": ("status_D", "sum"),
                    "PREVIOUS_STATUS_K_COUNT": ("status_K", "sum"),
                    "PREVIOUS_STATUS_T_COUNT": ("status_T", "sum"),
                    "PREVIOUS_CURRENT_DEBT": ("currdebt_94A", "sum"),
                    "PREVIOUS_OUTSTANDING_DEBT": ("outstandingdebt_522A", "sum"),
                    "PREVIOUS_PAYMENT_COUNT": ("pmtnum_8L", "sum"),
                    "PREVIOUS_MEAN_AMOUNT": ("credamount_590A", "mean"),
                    "PREVIOUS_MAX_AMOUNT": ("credamount_590A", "max"),
                    "PREVIOUS_MEAN_ANNUITY": ("annuity_853A", "mean"),
                    "PREVIOUS_MEAN_TENOR": ("tenor_203L", "mean"),
                    "PREVIOUS_MEAN_INCOME": ("mainoccupationinc_437A", "mean"),
                    "PREVIOUS_MAX_DPD": ("actualdpd_943P", "max"),
                    "PREVIOUS_MAX_DPD_TOLERANCE": ("maxdpdtolerance_577P", "max"),
                    "PREVIOUS_DAYS_SINCE_LAST": ("created_days", "max"),
                    "PREVIOUS_DAYS_SINCE_FIRST": ("created_days", "min"),
                    "PREVIOUS_DAYS_SINCE_LAST_PAYMENT": ("last_payment_days", "max"),
                },
            )
        )
    out = pd.concat(pieces).reindex(base.index)
    has = out["PREVIOUS_APPLICATION_COUNT"].notna()
    with np.errstate(invalid="ignore", divide="ignore"):
        out["PREVIOUS_REJECTED_SHARE"] = (
            out["PREVIOUS_REJECTED_COUNT"] / out["PREVIOUS_APPLICATION_COUNT"]
        )
    out["PREVIOUS_HAS_RECORD"] = has.astype("float32")
    return _fill_counts(out, has, ("COUNT", "_DEBT"))


def cr24_tax(archive: Cr24Archive, base: pd.DataFrame) -> pd.DataFrame:
    """Employer tax deductions from registry source A.

    The archive has three registry sources for different periods: C for
    weeks 0-40, A for weeks 34-91 and B for weeks 62-91. B appears only in
    the test weeks, with amounts on a different scale, and C ends before the
    test weeks, so a model trained on them is tested on data it never saw.
    Source A covers training, validation and test, so only A is used.
    Registry dates mark when it was checked, around the decision, so records
    are not dropped by date.
    """
    sources = {
        "A": ("tax_registry_a_1", "amount_4527230A", "name_4527232M"),
    }
    long = []
    for table, amount, employer in sources.values():
        f = archive.frame(table, ["case_id", amount, employer])
        long.append(
            pd.DataFrame(
                {
                    "case_id": f["case_id"],
                    "amount": f[amount].astype(float),
                    "employer": f[employer].replace(MISSING_CODE, np.nan),
                }
            )
        )
    f = pd.concat(long, ignore_index=True)
    out = _aggregate(
        f,
        {
            "TAX_RECORD_COUNT": ("amount", "size"),
            "TAX_TOTAL_AMOUNT": ("amount", "sum"),
            "TAX_MEAN_AMOUNT": ("amount", "mean"),
            "TAX_MAX_AMOUNT": ("amount", "max"),
            "TAX_MIN_AMOUNT": ("amount", "min"),
        },
    )
    out["TAX_EMPLOYER_COUNT"] = f.dropna(subset=["employer"]).groupby("case_id")[
        "employer"
    ].nunique()
    out = out.reindex(base.index)
    has = out["TAX_RECORD_COUNT"].notna()
    out["TAX_HAS_RECORD"] = has.astype("float32")
    return _fill_counts(out, has, ("COUNT", "_TOTAL_AMOUNT"))


def cr24_accounts(archive: Cr24Archive, base: pd.DataFrame) -> pd.DataFrame:
    """Deposits and debit cards."""
    deposit = archive.frame(
        "deposit_1", ["case_id", "amount_416A", "openingdate_313D", "contractenddate_991D"]
    )
    decision = _decision_for(deposit, base)
    deposit["open_days"] = _days(deposit["openingdate_313D"], decision)
    deposit = deposit[~(deposit["open_days"] > 0)]
    end = _days(deposit["contractenddate_991D"], _decision_for(deposit, base))
    deposit["still_open"] = (end.isna() | (end > 0)).astype(float)
    deposits = _aggregate(
        deposit,
        {
            "ACCOUNT_DEPOSIT_COUNT": ("amount_416A", "size"),
            "ACCOUNT_DEPOSIT_TOTAL_AMOUNT": ("amount_416A", "sum"),
            "ACCOUNT_DEPOSIT_OPEN_COUNT": ("still_open", "sum"),
            "ACCOUNT_DEPOSIT_DAYS_SINCE_FIRST": ("open_days", "min"),
        },
    )
    card = archive.frame(
        "debitcard_1",
        ["case_id", "last180dayaveragebalance_704A", "last180dayturnover_1134A",
         "last30dayturnover_651A", "openingdate_857D"],
    )
    card["open_days"] = _days(card["openingdate_857D"], _decision_for(card, base))
    card = card[~(card["open_days"] > 0)]
    cards = _aggregate(
        card,
        {
            "ACCOUNT_CARD_COUNT": ("open_days", "size"),
            "ACCOUNT_CARD_BALANCE_180D_AMOUNT": ("last180dayaveragebalance_704A", "sum"),
            "ACCOUNT_CARD_TURNOVER_180D_AMOUNT": ("last180dayturnover_1134A", "sum"),
            "ACCOUNT_CARD_TURNOVER_30D_AMOUNT": ("last30dayturnover_651A", "sum"),
            "ACCOUNT_CARD_DAYS_SINCE_FIRST": ("open_days", "min"),
        },
    )
    # The account money-flow table (other_1) starts in week 54, after the
    # training weeks, so it is not used.
    out = pd.concat([deposits, cards], axis=1).reindex(base.index)
    has = out[["ACCOUNT_DEPOSIT_COUNT", "ACCOUNT_CARD_COUNT"]].notna().any(axis=1)
    out["ACCOUNT_HAS_RECORD"] = has.astype("float32")
    return _fill_counts(out, has, ("COUNT", "_AMOUNT"))


def cr24_build(archive: Cr24Archive) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Return the features (with TARGET) and the audit groups, one row per application."""
    base = cr24_base(archive)
    print("base", len(base), flush=True)
    static = cr24_static(archive, base)
    print("main table", static.shape, flush=True)
    cb, cb_birth = cr24_static_cb(archive, base)
    print("bureau summary", cb.shape, flush=True)
    person, audit = cr24_person(archive, base)
    print("person", person.shape, flush=True)
    bureau = cr24_bureau(archive, base)
    print("credit bureau", bureau.shape, flush=True)
    previous = cr24_previous(archive, base)
    print("previous applications", previous.shape, flush=True)
    tax = cr24_tax(archive, base)
    print("tax registry", tax.shape, flush=True)
    accounts = cr24_accounts(archive, base)
    print("bank accounts", accounts.shape, flush=True)

    features = pd.concat([static, cb, person, bureau, previous, tax, accounts], axis=1)
    # Previous applications also count when only the main table records one.
    has_previous = (features["PREVIOUS_HAS_RECORD"] > 0) | features[
        "PREVIOUS_lastapplicationdate_877D"
    ].notna()
    features["PREVIOUS_HAS_RECORD"] = has_previous.astype("float32")
    features.insert(0, TARGET, base[TARGET].astype("int8"))

    birth = audit["birth"].fillna(cb_birth)
    groups = pd.DataFrame(
        {
            "WEEK_NUM": base["WEEK_NUM"],
            "AGE_YEARS": ((base["decision"] - birth).dt.days / 365.25).astype("float32"),
            "CODE_GENDER": audit["CODE_GENDER"],
            "THIN_FILE": (features["BUREAU_HAS_RECORD"] == 0),
        },
        index=base.index,
    )
    return features, groups


def cr24_split(week: pd.Series) -> pd.Series:
    """Train, validation or test by decision week; 'unused' before TRAIN_FIRST_WEEK."""
    return pd.Series(
        np.select(
            [week < TRAIN_FIRST_WEEK, week <= TRAIN_LAST_WEEK, week <= VALIDATION_LAST_WEEK],
            ["unused", "train", "validation"],
            "test",
        ),
        index=week.index,
    )


def cr24_drop_unusable(features: pd.DataFrame, train: pd.Series) -> list[str]:
    """Drop columns that are constant or empty in training, or text with too
    many levels; return their names. Record flags are always kept."""
    unusable = []
    for column in features:
        if column == TARGET or column.endswith("HAS_RECORD"):
            continue
        values = features.loc[train, column]
        levels = values.nunique(dropna=True)
        if levels <= 1 or values.dtype == object and levels > MAX_CATEGORIES:
            unusable.append(column)
    features.drop(columns=unusable, inplace=True)
    return unusable


def cr24_save(features: pd.DataFrame, groups: pd.DataFrame, folder: Path) -> None:
    split = cr24_split(groups["WEEK_NUM"])
    dropped = cr24_drop_unusable(features, split == "train")
    if dropped:
        print("dropped unusable columns:", dropped, flush=True)
    folder.mkdir(parents=True, exist_ok=True)
    for name in ("train", "validation", "test"):
        rows = split == name
        features[rows].reset_index().to_parquet(folder / f"{name}.parquet", index=False)
        groups[rows].reset_index().to_parquet(folder / f"{name}_groups.parquet", index=False)
        print(name, int(rows.sum()), "rows", flush=True)


def cr24_data_type(feature: str) -> str:
    """The data type a feature belongs to, or 'application details'."""
    for name, prefix in DATA_TYPE_PREFIXES.items():
        if feature.startswith(prefix):
            return name
    return "application details"


FEATURE_DICTIONARY = Path("outputs/credit_risk/home_credit_2024/feature_dictionary.csv")
# Plain names for the features this module builds; the others take their
# description from the archive's feature_definitions.csv.
BUILT_FEATURE_NAMES = {
    "BUREAU_CONTRACT_COUNT": "Loans in the credit bureau",
    "BUREAU_ACTIVE_COUNT": "Active loans in the credit bureau",
    "BUREAU_CLOSED_COUNT": "Closed loans in the credit bureau",
    "BUREAU_ACTIVE_OUTSTANDING": "Outstanding amount on active bureau loans",
    "BUREAU_ACTIVE_OVERDUE": "Overdue amount on active bureau loans",
    "BUREAU_ACTIVE_DEBT": "Debt on active bureau loans",
    "BUREAU_ACTIVE_DEBT_OVERDUE": "Overdue debt on active bureau loans",
    "BUREAU_ACTIVE_CREDIT_LIMIT": "Credit limit of active bureau loans",
    "BUREAU_ACTIVE_INSTALMENT": "Instalments on active bureau loans",
    "BUREAU_CLOSED_TOTAL_AMOUNT": "Total of closed bureau loans",
    "BUREAU_PROLONGATIONS": "Bureau loan extensions",
    "BUREAU_ACTIVE_MAX_DPD": "Most days overdue, active bureau loans",
    "BUREAU_CLOSED_MAX_DPD": "Most days overdue, closed bureau loans",
    "BUREAU_ACTIVE_MAX_OVERDUE": "Largest overdue amount, active bureau loans",
    "BUREAU_CLOSED_MAX_OVERDUE": "Largest overdue amount, closed bureau loans",
    "BUREAU_ACTIVE_OVERDUE_INSTALMENTS": "Overdue instalments, active bureau loans",
    "BUREAU_CLOSED_OVERDUE_INSTALMENTS": "Overdue instalments, closed bureau loans",
    "BUREAU_ACTIVE_MEAN_RATE": "Average interest rate of active bureau loans",
    "BUREAU_DAYS_SINCE_LAST_CLOSED": "Days since a bureau loan was last closed",
    "BUREAU_DAYS_SINCE_FIRST_START": "Days since the first bureau loan started",
    "BUREAU_DAYS_TO_LAST_ACTIVE_END": "Days until the last active bureau loan ends",
    "BUREAU_PAYMENT_MONTHS": "Months of bureau payment history",
    "BUREAU_LATE_MONTHS": "Months paid late in the bureau history",
    "BUREAU_PAYMENT_MAX_DPD": "Most days late in the bureau history",
    "BUREAU_PAYMENT_OVERDUE_TOTAL": "Total overdue in the bureau history",
    "BUREAU_B_CONTRACT_COUNT": "Secured loans in the credit bureau",
    "BUREAU_B_AMOUNT": "Amount of secured bureau loans",
    "BUREAU_B_DEBT": "Debt on secured bureau loans",
    "BUREAU_B_DEBT_PAST_DUE": "Past-due debt on secured bureau loans",
    "BUREAU_B_MAX_DPD": "Most days overdue, secured bureau loans",
    "BUREAU_B_DAYS_OVERDUE": "Days overdue, secured bureau loans",
    "BUREAU_ACTIVE_OVERDUE_SHARE": "Share of active bureau debt overdue",
    "BUREAU_LATE_SHARE": "Share of bureau months paid late",
    "BUREAU_HAS_RECORD": "Has a credit bureau record",
    "PREVIOUS_APPLICATION_COUNT": "Previous applications",
    "PREVIOUS_REJECTED_COUNT": "Previous applications rejected",
    "PREVIOUS_CANCELLED_COUNT": "Previous applications cancelled",
    "PREVIOUS_CARD_COUNT": "Previous card products",
    "PREVIOUS_STATUS_A_COUNT": "Previous applications with status A",
    "PREVIOUS_STATUS_D_COUNT": "Previous applications with status D",
    "PREVIOUS_STATUS_K_COUNT": "Previous applications with status K",
    "PREVIOUS_STATUS_T_COUNT": "Previous applications with status T",
    "PREVIOUS_CURRENT_DEBT": "Current debt from previous loans",
    "PREVIOUS_OUTSTANDING_DEBT": "Outstanding debt from previous loans",
    "PREVIOUS_PAYMENT_COUNT": "Payments made on previous loans",
    "PREVIOUS_MEAN_AMOUNT": "Average amount of previous applications",
    "PREVIOUS_MAX_AMOUNT": "Largest previous application",
    "PREVIOUS_MEAN_ANNUITY": "Average instalment of previous loans",
    "PREVIOUS_MEAN_TENOR": "Average length of previous loans",
    "PREVIOUS_MEAN_INCOME": "Income stated in previous applications",
    "PREVIOUS_MAX_DPD": "Most days overdue on previous loans",
    "PREVIOUS_MAX_DPD_TOLERANCE": "Most days overdue on previous loans (with tolerance)",
    "PREVIOUS_DAYS_SINCE_LAST": "Days since the last previous application",
    "PREVIOUS_DAYS_SINCE_FIRST": "Days since the first previous application",
    "PREVIOUS_DAYS_SINCE_LAST_PAYMENT": "Days since the last payment on a previous loan",
    "PREVIOUS_REJECTED_SHARE": "Share of previous applications rejected",
    "PREVIOUS_HAS_RECORD": "Has previous applications",
    "PAYMENT_HAS_RECORD": "Has instalment payments with the lender",
    "TAX_RECORD_COUNT": "Tax deduction records",
    "TAX_TOTAL_AMOUNT": "Total tax deductions",
    "TAX_MEAN_AMOUNT": "Average tax deduction",
    "TAX_MAX_AMOUNT": "Largest tax deduction",
    "TAX_MIN_AMOUNT": "Smallest tax deduction",
    "TAX_EMPLOYER_COUNT": "Employers in the tax registry",
    "TAX_SUMMARY_MEAN_AMOUNT": "Average tax deduction (summary)",
    "TAX_SUMMARY_COUNT": "Tax deductions (summary)",
    "TAX_HAS_RECORD": "Has tax registry records",
    "ACCOUNT_DEPOSIT_COUNT": "Deposit accounts",
    "ACCOUNT_DEPOSIT_TOTAL_AMOUNT": "Total in deposit accounts",
    "ACCOUNT_DEPOSIT_OPEN_COUNT": "Open deposit accounts",
    "ACCOUNT_DEPOSIT_DAYS_SINCE_FIRST": "Days since the first deposit account opened",
    "ACCOUNT_CARD_COUNT": "Debit cards",
    "ACCOUNT_CARD_BALANCE_180D_AMOUNT": "Average debit card balance, last 180 days",
    "ACCOUNT_CARD_TURNOVER_180D_AMOUNT": "Debit card turnover, last 180 days",
    "ACCOUNT_CARD_TURNOVER_30D_AMOUNT": "Debit card turnover, last 30 days",
    "ACCOUNT_CARD_DAYS_SINCE_FIRST": "Days since the first debit card opened",
    "ACCOUNT_HAS_RECORD": "Has deposit or debit card records",
    "APP_PERSON_COUNT": "People listed on the application",
}


def cr24_feature_dictionary(archive: Cr24Archive, features: list[str]) -> pd.DataFrame:
    """A readable name and the data type of every feature."""
    definitions = pd.read_csv(archive.zip.open("feature_definitions.csv")).set_index(
        "Variable"
    )["Description"]
    rows = []
    for feature in features:
        original = feature.split("_", 1)[1] if "_" in feature else feature
        name = BUILT_FEATURE_NAMES.get(feature) or str(definitions.get(original, feature))
        rows.append(
            {"feature": feature, "name": name.rstrip("."), "data_type": cr24_data_type(feature)}
        )
    return pd.DataFrame(rows)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--archive", type=Path, default=ARCHIVE)
    parser.add_argument("--output", type=Path, default=PROCESSED_DIR)
    options = parser.parse_args()
    features, groups = cr24_build(Cr24Archive(options.archive))
    print("features", features.shape, flush=True)
    archive = Cr24Archive(options.archive)
    cr24_save(features, groups, options.output)
    columns = [c for c in features if c != TARGET]
    FEATURE_DICTIONARY.parent.mkdir(parents=True, exist_ok=True)
    cr24_feature_dictionary(archive, columns).to_csv(FEATURE_DICTIONARY, index=False)
    print(f"Saved to {options.output} and {FEATURE_DICTIONARY}")


if __name__ == "__main__":
    main()
