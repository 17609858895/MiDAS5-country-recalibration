"""Which digesters to label: community-balanced versus simple random selection.

Before any measurement, the genus CLR profiles of a new country's digesters are available.  For
k local labels, every k-subset of the country's digesters (20,000 random subsets when there are
more) is scored by the squared distance between its mean and the country mean on the first three
within-country principal components of those profiles.  The balanced design draws uniformly from
the 5% best-balanced subsets; the simple design draws uniformly from all subsets.

For each held-out country the expectations over the design are computed exactly from the stored
LOCO residuals of the primary learner:
  - squared error of the labelled mean residual about the country mean residual (offset error);
  - EB-corrected squared error on the unlabelled digesters (shrinkage components as in
    17_label_budget.py and 18_srt_label_budget.py).
Under simple random sampling without replacement the offset error equals S^2 (1/k - 1/n), so the
balanced error converts to an equivalent number of simple random labels, pooled over countries
with digester weights.
"""
import importlib
import itertools
import numpy as np
import pandas as pd
from scipy import stats
from sklearn.decomposition import PCA
from common import RES, amp_features, load_meta

sc = importlib.import_module("19_country_scaling")
TARGETS = ["Temperature", "log_NH4", "Digester_age", "pH", "log_SRT"]
KS = [2, 3, 5]
KEEP = 0.05
MAX_SUBSETS = 20000


def community_scores():
    X13, _, _ = amp_features("V13")
    X35, _, _ = amp_features("V35")
    X = X13.join(X35, how="inner")
    meta = load_meta().loc[X.index]
    return X.groupby(meta.Digester.values).mean()


def subsets(n, k, rng):
    from math import comb
    if comb(n, k) <= MAX_SUBSETS:
        return np.array(list(itertools.combinations(range(n), k)))
    return np.array([np.sort(rng.choice(n, k, replace=False)) for _ in range(MAX_SUBSETS)])


if __name__ == "__main__":
    Xd = community_scores()
    rng = np.random.default_rng(0)
    rows = []
    for t in TARGETS:
        folds = sc.full_folds(t)
        st = pd.read_pickle(RES / f"fewshot_preds_{t}.pkl")
        dig_of = pd.DataFrame(dict(dig=st["dig"], c=st["cty"])).drop_duplicates("dig").sort_values("dig")
        for c, f in folds.items():
            n = len(f["y"])
            digs = f["dig"] if "dig" in f else dig_of[dig_of.c == c].dig.values
            assert len(digs) == n
            r = f["y"] - f["p"]
            A = Xd.reindex(digs).values
            Z = PCA(min(3, n - 1), random_state=0).fit_transform(A - A.mean(0))
            Z = Z / (Z.std(0) + 1e-12)
            S2 = r.var(ddof=1)
            for k in KS:
                if n < k + 2:
                    continue
                C = subsets(n, k, rng)
                imb = ((Z[C].mean(1) - Z.mean(0)) ** 2).sum(1)
                keep = imb <= np.quantile(imb, KEEP)
                rbar = r[C].mean(1)
                off_err = (rbar - r.mean()) ** 2
                w = k * f["tau2"] / (k * f["tau2"] + f["sig2"])
                # EB error on the unlabelled digesters of each subset
                tot = np.sum(r ** 2)
                lab_sq = np.sum(r[C] ** 2, axis=1)
                lab_sum = np.sum(r[C], axis=1)
                n_ev = n - k
                ev_sum = r.sum() - lab_sum
                sse_eb = (tot - lab_sq) - 2 * w * rbar * ev_sum + n_ev * (w * rbar) ** 2
                rows.append(dict(target=t, country=c, k=k, n=n, S2=S2,
                                 off_simple=off_err.mean(), off_balanced=off_err[keep].mean(),
                                 off_simple_theory=S2 * (1 / k - 1 / n),
                                 sse_eb_simple=sse_eb.mean(), sse_eb_balanced=sse_eb[keep].mean(),
                                 n_subsets=len(C)))
    R = pd.DataFrame(rows)
    R.to_csv(RES / "label_selection_per_country.csv", index=False)
    summ = []
    for (t, k), g in R.groupby(["target", "k"]):
        w = g.n
        inv_k = ((w * g.off_balanced).sum() + (w * g.S2 / g.n).sum()) / (w * g.S2).sum()
        wil = stats.wilcoxon(g.off_balanced, g.off_simple)
        summ.append(dict(target=t, k=k, countries=len(g), improved=int((g.off_balanced < g.off_simple).sum()),
                         offset_error_ratio=(w * g.off_balanced).sum() / (w * g.off_simple).sum(),
                         k_equivalent=1 / inv_k, wilcoxon_p=wil.pvalue,
                         eb_mse_ratio=g.sse_eb_balanced.sum() / g.sse_eb_simple.sum()))
    S = pd.DataFrame(summ)
    S.to_csv(RES / "label_selection_summary.csv", index=False)
    pd.set_option("display.width", 200)
    print("theory check (max rel. diff, exact enumeration only):",
          (abs(R.off_simple - R.off_simple_theory) / R.off_simple_theory)[R.n_subsets < MAX_SUBSETS].max())
    print(S.round(3).to_string(index=False))
