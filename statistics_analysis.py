"""Statistics (paper Section 2.12).
Usage: python statistics_analysis.py eeg_features.xlsx OUT_FOLDER [--drop-low-quality]"""
import re
import sys
from itertools import combinations
from pathlib import Path

import numpy as np
import pandas as pd
import pingouin as pg
from scipy import stats
from statsmodels.stats.multitest import multipletests

PHASES = ["EO_base", "EC_base", "Med_P1", "Post_EC", "Post_EO"]
BANDS = ["Delta", "Theta", "Alpha", "Beta", "Gamma"]
EPS = 1e-12


def load(xlsx, drop_low=False):
    wide = pd.read_excel(xlsx, sheet_name="Channel")
    pat = re.compile(rf"^({'|'.join(PHASES)})_([A-Z0-9]+)_({'|'.join(BANDS)})$")
    cols = [c for c in wide.columns if pat.match(c)]
    long = wide.melt(id_vars=["ID", "Group"], value_vars=cols)
    long[["Phase", "Channel", "Band"]] = long.pop("variable").str.extract(pat)
    long = long[long.Group != "Unknown"].dropna(subset=["value"])
    if drop_low:
        rej = pd.read_excel(xlsx, sheet_name="Rejection")
        rej = rej[rej.Status.str.startswith("LOW_QUALITY") & (rej.Day == 1)]
        bad = set(zip(rej.ID, rej.Segment, rej.Channel))
        keep = [k not in bad for k in zip(long.ID, long.Phase, long.Channel)]
        long = long[keep]
    total = long.groupby(["ID", "Phase", "Channel"])["value"].transform("sum")
    count = long.groupby(["ID", "Phase", "Channel"])["value"].transform("size")
    long["y"] = np.log(long["value"] / total + EPS)
    return long[count == len(BANDS)]


def anova(long):
    rows, checks = [], []
    for (ch, band), d in long.groupby(["Channel", "Band"]):
        full = d.groupby("ID").Phase.nunique()
        d = d[d.ID.isin(full[full == len(PHASES)].index)]
        if d.groupby("Group").ID.nunique().min() < 3 or d.Group.nunique() < 2:
            continue
        t = pg.mixed_anova(d, dv="y", within="Phase", between="Group",
                           subject="ID", correction=True)
        t.columns = [c.replace("-", "_") for c in t.columns]
        t.insert(0, "Channel", ch)
        t.insert(1, "Band", band)
        t["N"] = d.ID.nunique()
        rows.append(t)
        res = (d.y - d.groupby(["Group", "Phase"]).y.transform("mean")
               - d.groupby("ID").y.transform("mean")
               + d.groupby("Group").y.transform("mean"))
        sph = pg.sphericity(d, dv="y", within="Phase", subject="ID")
        checks.append(dict(Channel=ch, Band=band, Shapiro_p=stats.shapiro(res).pvalue,
                           Mauchly_p=sph.pval))
    if not rows:
        return pd.DataFrame(), pd.DataFrame()
    out = pd.concat(rows, ignore_index=True)
    pcol = "p_unc"
    if "p_GG_corr" in out:
        use = out.Source.isin(["Phase", "Interaction"]) & out.p_GG_corr.notna()
        out["p_used"] = out.p_GG_corr.where(use, out[pcol])
    else:
        out["p_used"] = out[pcol]
    for _, idx in out.groupby("Source").groups.items():   # one FDR family per effect
        out.loc[idx, "q"] = multipletests(out.loc[idx, "p_used"], method="fdr_bh")[1]
    return out, pd.DataFrame(checks)


def posthoc(long):
    rows = []
    for (ch, band), d in long.groupby(["Channel", "Band"]):
        for group, g in d.groupby("Group"):
            w = g.pivot_table(index="ID", columns="Phase", values="y")
            for a, b in combinations([p for p in PHASES if p in w], 2):
                x = w[[a, b]].dropna()
                if len(x) < 3:
                    continue
                diff = x[a] - x[b]
                rows.append(dict(Type="within", Channel=ch, Band=band, Level=group,
                                 Comparison=f"{a} - {b}", Test="paired t", n=len(x),
                                 p=stats.ttest_rel(x[a], x[b]).pvalue,
                                 cohens_d=diff.mean() / diff.std()))
        for phase, g in d.groupby("Phase"):
            for a, b in combinations(sorted(g.Group.unique()), 2):
                x, y = g.y[g.Group == a], g.y[g.Group == b]
                if min(len(x), len(y)) < 3:
                    continue
                normal = min(stats.shapiro(x).pvalue, stats.shapiro(y).pvalue) >= 0.05
                if normal:
                    equal = stats.levene(x, y).pvalue >= 0.05
                    test = "Student t" if equal else "Welch t"
                    p = stats.ttest_ind(x, y, equal_var=equal).pvalue
                else:
                    test, p = "Mann-Whitney U", stats.mannwhitneyu(x, y).pvalue
                rows.append(dict(Type="between", Channel=ch, Band=band, Level=phase,
                                 Comparison=f"{a} - {b}", Test=test,
                                 n=len(x) + len(y), p=p,
                                 cohens_d=pg.compute_effsize(x, y, eftype="cohen")))
    out = pd.DataFrame(rows)
    for _, idx in out.groupby("Type").groups.items():
        out.loc[idx, "q"] = multipletests(out.loc[idx, "p"], method="fdr_bh")[1]
    return out


if __name__ == "__main__":
    if len(sys.argv) < 3:
        sys.exit(__doc__)
    folder = Path(sys.argv[2])
    folder.mkdir(parents=True, exist_ok=True)
    data = load(sys.argv[1], "--drop-low-quality" in sys.argv)
    a, c = anova(data)
    a.to_csv(folder / "anova.csv", index=False)
    c.to_csv(folder / "assumption_checks.csv", index=False)
    posthoc(data).to_csv(folder / "posthoc.csv", index=False)
    print("Saved to", folder)
