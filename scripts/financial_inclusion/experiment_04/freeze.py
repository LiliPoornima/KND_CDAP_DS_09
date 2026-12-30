"""Publish the selected four-profile development solution."""
import hashlib
import json

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import scipy
import sklearn

from .compare import REPORT
from .foundation import DATA, ID, FORM, fields
from backend.src.financial_inclusion.experiment_04.scores import score, gaps, top_two, ITEMS, DIMS
from backend.src.financial_inclusion.experiment_04.profiles import assign

NAMES = ["Multiple inclusion barriers", "Financially active with limited phone protection",
         "Connected with limited financial access and use", "Broad digital participation"]
SHORT = ["Connectivity", "Access", "Usage", "Safety", "Resilience"]


def plots(scores, means, reference):
    fig, axes = plt.subplots(1, 5, figsize=(12, 3), layout="constrained", sharey=True)
    for ax, dim, short in zip(axes, DIMS, SHORT):
        ax.hist(scores[dim], bins=np.linspace(0, 100, 21)/100, color="#117c77")
        ax.set_title(short)
        ax.axvline(reference[dim], color="#c54b1b", ls="--")
    axes[0].set_ylabel("Respondents")
    fig.suptitle("Development scores   /   50,000 respondents   /   dashed line shows mean")
    fig.savefig(REPORT/"distributions.png", dpi=160)
    for name, data, title in [
        ("correlations", scores.corr(method="spearman"), "Spearman correlations"),
        ("profiles", means*100, "Profile means out of 100"),
        ("gaps", gaps(means, reference)*100, "Points below development mean")]:
        fig, ax = plt.subplots(figsize=(9, 3.7), layout="constrained")
        corr = name == "correlations"
        limit = 1 if corr else 100
        ax.imshow(data, aspect="auto", cmap="Oranges" if name == "gaps" else "BuGn",
                  vmin=0, vmax=limit)
        ax.set_xticks(range(5), SHORT)
        ax.set_yticks(range(len(data)), SHORT if corr else data.index)
        for (i,j), x in np.ndenumerate(data.to_numpy()):
            ax.text(j, i, f"{x:.2f}" if corr else f"{x:.1f}", ha="center", va="center",
                    color="white" if x > .58*limit else "#102440")
        ax.set_title(title, pad=14)
        fig.savefig(REPORT/f"{name}.png", dpi=160)
    plt.close("all")


def main():
    form = (FORM/"questions.json").read_bytes()
    assert json.loads(form)["fields"] == json.loads(json.dumps(fields))
    df = pd.read_csv(DATA/"development.csv").set_index(ID)
    scores, values, reasons = score(df)
    pd.testing.assert_frame_equal(scores, pd.read_csv(DATA/"scores.csv", index_col=ID))
    c = json.loads((REPORT/"centers.json").read_text())["KMeans_4"]
    order = sorted(range(4), key=lambda i: (c[i], i))
    profiles = [dict(id=f"C02-P{j:02}", name=NAMES[j], center=c[i], original=i)
                for j, i in enumerate(order)]
    ref = scores.mean().to_dict()
    model = dict(version="04.2", dimensions=DIMS, indicators=ITEMS, reference=ref, profiles=profiles,
                 form_sha256=hashlib.sha256(form).hexdigest(), method="KMeans", n_init=30,
                 seed=42, sklearn=sklearn.__version__, scipy=scipy.__version__, numpy=np.__version__,
                 formula="Mean of applicable indicators, structural zeros included. Require all applicable answers.")
    ids = pd.Series(assign(scores, model), index=df.index, name="profile")
    group = scores.groupby(ids)
    means = group.mean()
    assert np.allclose(means, np.array(c)[order], atol=.002)
    summary = pd.DataFrame(dict(name=NAMES, count=group.size(), share=group.size()/len(df),
                                weighted_share=df.wgt.groupby(ids).sum()/df.wgt.sum(),
                                mean_usage_count=values.usage_applicable_count.groupby(ids).mean()))
    summary.join(means).join(group.std().add_suffix("_sd")).to_csv(REPORT/"profiles.csv")
    gaps(means, ref).to_csv(REPORT/"profile_gaps.csv")
    delta = gaps(scores, ref)
    ranked = pd.DataFrame([top_two(row) for row in delta.to_dict("records")],
                          columns=["first", "second"], index=df.index)
    ids.to_frame().join(delta).join(ranked).to_csv(DATA/"development_gaps.csv")
    ids.to_csv(DATA/"development_labels.csv")
    (REPORT/"model.json").write_text(json.dumps(model, indent=2))
    plots(scores, means, ref)


if __name__ == "__main__":
    main()
