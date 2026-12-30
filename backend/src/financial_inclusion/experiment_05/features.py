"""Nominal categories shared by development and preview. -1 denotes unavailable."""
import pandas as pd
from ..experiment_04.contract import fields

SHORT = ["con1","internet_use","account"]
RICH = SHORT + ["merchantpay_dig","pay_utilities","receive_wages","receive_transfers",
                "domestic_remittances","saved","fin24b","con9"]


def encode(frame):
    x = frame.reindex(columns=RICH).copy()
    for key in RICH:
        codes = [code for code,opt in fields[key]["options"].items()
                 if opt[1] in ("valid","not_applicable")]
        x[key] = x[key].where(x[key].isin(codes),-1).astype(int)
    x.loc[x.con1.eq(2),"con9"] = -2
    return x


def enough(x, keys):
    # A known phone status and internet answer, plus at least half of remaining
    # applicable items. A structural phone skip supplies no extra evidence.
    optional = x[[k for k in keys if k not in ("con1","internet_use")]]
    return x.con1.gt(0) & x.internet_use.ge(0) & (
        2*optional.ge(0).sum(axis=1)>=optional.ne(-2).sum(axis=1))
