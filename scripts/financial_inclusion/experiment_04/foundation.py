"""Run from repository root with python -m scripts.financial_inclusion.experiment_04.foundation."""
import hashlib
import json
import platform
from pathlib import Path

import pandas as pd

from backend.src.financial_inclusion.experiment_04.contract import fields, states

ROOT = Path(__file__).resolve().parents[3]
EXP = Path("financial_inclusion/experiment_04")
DATA = ROOT / "data" / EXP
OUT = ROOT / "outputs" / EXP
FORM = ROOT / "frontend" / EXP
RAW = DATA.parent / "raw/findex_microdata_2025_labelled_update112425.csv"
ID, GEO = "wpid_random", "economycode"
META = "year economy economycode regionwb pop_adult wpid_random wgt female age educ inc_q emp_in urbanicity".split()
SEED = 42


def split(core, size=50000):
    if not 0 < size < len(core):
        raise ValueError("Review development allocation")
    counts = core.groupby(GEO).size()
    quota = counts * size // len(core)
    remainder = (counts * size % len(core)).sort_values(ascending=False, kind="stable")
    quota.loc[remainder.index[:size-quota.sum()]] += 1
    manifest = core[[ID, GEO, "economy"]].copy()
    manifest["digest"] = manifest[ID].map(lambda x: hashlib.sha256(f"{SEED}:{x}".encode()).hexdigest())
    manifest = manifest.sort_values([GEO, "digest", ID]).drop(columns="digest")
    dev = manifest.groupby(GEO).cumcount() < manifest[GEO].map(quota)
    manifest["split"] = dev.map({True: "development", False: "test"})
    assert manifest[ID].is_unique and dev.sum() == size
    assert (pd.crosstab(manifest[GEO], manifest.split) > 0).all().all()
    return manifest


def main():
    for folder in (DATA, OUT, FORM):
        folder.mkdir(exist_ok=True, parents=True)
    df = pd.read_csv(RAW, low_memory=False, float_precision="round_trip")
    duplicates = int(df.duplicated().sum())
    audit = dict(source=RAW.name, sha256=hashlib.sha256(RAW.read_bytes()).hexdigest(),
                 python=platform.python_version(), pandas=pd.__version__, seed=SEED,
                 shape=df.shape, missing=int(df.isna().sum().sum()), duplicates=duplicates,
                 unique_ids=df[ID].nunique(), economies=df[GEO].nunique(),
                 merchant_without_composite=int(((df.merchantpay_dig == 1) & (df.anydigpayment == 0)).sum()))
    (OUT/"audit.json").write_text(json.dumps(audit, indent=2))
    coverage = df.groupby(GEO).count()
    coverage.insert(0, "rows", df.groupby(GEO).size())
    coverage.to_csv(OUT/"nonmissing_by_economy.csv")
    columns = []
    for name, x in df.items():
        codes = x.value_counts().sort_index()
        columns.append([name, x.dtype, x.isna().sum(), len(codes), len(coverage) if name == GEO else coverage[name].gt(0).sum(),
                        json.dumps(codes.to_dict()) if name not in (ID, "wgt") else "continuous or ID"])
    pd.DataFrame(columns, columns=["variable","dtype","missing","unique","economies","counts"]).to_csv(
        OUT/"columns.csv", index=False)
    assert not duplicates and df[ID].is_unique and df[[ID,GEO]].notna().all().all()
    assert pd.api.types.is_integer_dtype(df[ID]) and df.wgt.gt(0).all()

    contract = dict(version="04.1", fields=fields, option_format=["label","state","proposed_value"],
                    unanswered="Use null for missing. Preserve unknown/refused separately as form metadata when no survey code exists.",
                    confirm_if={"account": 0, "fin2": 1})
    (FORM/"questions.json").write_text(json.dumps(contract, indent=2), encoding="utf8")
    status = states(df)
    pd.concat({k: pd.crosstab(df[GEO], status[k]) for k in status},
              names=["variable", GEO]).fillna(0).astype(int).to_csv(OUT/"routing.csv")
    status.apply(lambda s: s.value_counts()).T.fillna(0).astype(int).to_csv(OUT/"states.csv")
    valid = status.isin(["valid", "not_applicable", "structural_zero"])
    stages = pd.DataFrame({"raw": True, "phone": df.con1.eq(1)}, index=df.index)
    for dimension in dict.fromkeys(f["dimension"] for f in fields.values()):
        keys = [k for k, spec in fields.items() if spec["dimension"] == dimension]
        stages[dimension] = stages.iloc[:, -1] & valid[keys].all(axis=1)
    geographic = stages.groupby(df[GEO]).sum()
    geographic.to_csv(OUT/"retention_by_economy.csv")
    funnel = pd.DataFrame({"rows": stages.sum(), "economies": geographic.gt(0).sum()})
    funnel.to_csv(OUT/"funnel.csv")
    print(audit, funnel, sep="\n")
    eligible = stages.iloc[:, -1]
    groups = df["female educ inc_q emp_in urbanicity regionwb".split()].copy()
    groups["age"] = pd.cut(df.age, [-1,24,34,44,54,64,200])
    pd.concat({k: stages.groupby(groups[k].astype("string").fillna("missing")).sum()
               for k in groups}, names=["attribute","group"]).to_csv(OUT/"subgroups.csv")
    core = df.loc[eligible, META + list(fields)]
    manifest = split(core)
    core.to_csv(DATA/"eligible_core.csv", index=False)
    manifest.to_csv(DATA/"split_manifest.csv", index=False)
    for label, rows in manifest.groupby("split"):
        core.loc[rows.index].to_csv(DATA/f"{label}.csv", index=False)
    print(manifest.split.value_counts())


if __name__ == "__main__":
    main()

