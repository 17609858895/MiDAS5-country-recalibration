"""More training countries versus a few local labels.

For every held-out country (LOCO), the primary ExtraTrees learner is refitted on random subsets
of m training countries (10 subsets per m) and predicts the held-out country; m = J - 1 uses the
stored outer predictions.  Pooled digester-level MSE is split into the country-offset part (squared
country mean residual) and the within-country part.

The two remedies are then compared on identical digesters: in countries with at least five
labelled digesters, 100 draws of k local labels define the unlabelled evaluation digesters, on
which the MSE reduction from about half to all training countries is compared with the reduction
from the EB offset update (shrinkage components of 17_label_budget.py and
18_srt_label_budget.py).  Intervals are percentile bootstraps over held-out countries.
"""
import importlib
import time
import numpy as np
import pandas as pd
from joblib import Parallel, delayed
from common import RES

bench = importlib.import_module("03_benchmark20")
fs = importlib.import_module("08_fewshot_recalibration")
lb = importlib.import_module("17_label_budget")
TARGETS = ["Temperature", "log_NH4", "Digester_age", "pH", "log_SRT"]
REPS = 10
KS = [1, 2, 3, 5]
N_DRAWS = 100
N_BOOT = 2000


def full_folds(target):
    """Digester-level outer LOCO predictions and inner-LOCO shrinkage components per country."""
    if target != "log_SRT":
        return {f["c"]: f for f in lb.folds_for(target)}
    comp = pd.read_csv(RES / "label_budget_srt_components_per_fold.csv").set_index("country")
    st = pd.read_pickle(RES / f"fewshot_preds_{target}.pkl")
    d = pd.DataFrame(dict(y=st["y"], p=st["pred"]["ET"], dig=st["dig"], c=st["cty"])).groupby("dig").agg(
        y=("y", "mean"), p=("p", "mean"), c=("c", "first"))
    return {c: dict(c=c, y=g.y.values, p=g.p.values, dig=g.index.values,
                    tau2=comp.loc[c, "tau2"], sig2=comp.loc[c, "sig2"]) for c, g in d.groupby("c")}


def scaling_predictions(target, X, T, meta, rng):
    ok = T[target].notna().values
    Xi, yi = X.values[ok], T[target].values[ok]
    dig, cty = meta.Digester.values[ok], meta.Country.values[ok]
    countries = np.array(sorted(set(cty)))
    J = len(countries)
    half = (J - 1) // 2
    levels = sorted({m for m in [2, 4, 6, 8, 10, 12, 14] if m < J - 1} | {half})
    jobs = []
    for c in countries:
        te = np.where(cty == c)[0]
        others = countries[countries != c]
        for m in levels:
            for r in range(REPS):
                sub = rng.choice(others, m, replace=False)
                jobs.append((c, m, r, np.where(np.isin(cty, sub))[0], te))
    out = Parallel(n_jobs=30, batch_size=2)(
        delayed(fs.fit_predict)("ET", Xi, yi, cty, tr, te) for (_, _, _, tr, te) in jobs)
    rows = []
    for (c, m, r, _, te), p in zip(jobs, out):
        d = pd.DataFrame(dict(y=yi[te], p=p, dig=dig[te])).groupby("dig").mean()
        rows.append(pd.DataFrame(dict(target=target, country=c, m=m, rep=r, dig=d.index, y=d.y.values, p=d.p.values)))
    return pd.concat(rows, ignore_index=True), J - 1, half


def summarise(P):
    rows = []
    for (t, m), g in P.groupby(["target", "m"]):
        g = g.assign(res=g.y - g.p)
        per_rep = g.groupby(["country", "rep"]).agg(n=("res", "size"), sse=("res", lambda v: np.sum(v ** 2)),
                                                    off=("res", lambda v: len(v) * v.mean() ** 2))
        per = per_rep.groupby("country").mean()
        N = per.n.sum()
        y_all = g[g.rep == g.rep.min()].y
        sst = np.sum((y_all - y_all.mean()) ** 2)
        rows.append(dict(target=t, m=m, MSE=per.sse.sum() / N, offset_MSE=per.off.sum() / N,
                         within_MSE=(per.sse - per.off).sum() / N, offset_share=per.off.sum() / per.sse.sum(),
                         R2=1 - per.sse.sum() / sst, n_digesters=int(N), n_countries=len(per)))
    return pd.DataFrame(rows)


def matched_comparison(target, P, folds, m_half, m_full, rng):
    half = P[(P.target == target) & (P.m == m_half)]
    rows = []
    for c, f in folds.items():
        n = len(f["y"])
        if n < 5:
            continue
        digs = f["dig"] if "dig" in f else None
        h = half[half.country == c]
        if digs is None:
            digs = h[h.rep == 0].dig.values  # same digester order as the fold (sorted index)
        hp = h.pivot_table(index="dig", columns="rep", values="p").reindex(digs).values
        for k in KS:
            if n < k + 2:
                continue
            w = k * f["tau2"] / (k * f["tau2"] + f["sig2"])
            for _ in range(N_DRAWS):
                lab = rng.choice(n, k, replace=False)
                ev = np.setdiff1d(np.arange(n), lab)
                r_full = f["y"] - f["p"]
                b = w * r_full[lab].mean()
                rows.append(dict(target=target, country=c, k=k, n_eval=len(ev),
                                 sse_half=np.mean(np.sum((f["y"][ev, None] - hp[ev]) ** 2, axis=0)),
                                 sse_full=np.sum(r_full[ev] ** 2),
                                 sse_eb=np.sum((r_full[ev] - b) ** 2)))
    return pd.DataFrame(rows)


def gains(M, rng):
    out = []
    for (t, k), g in M.groupby(["target", "k"]):
        per = g.groupby("country")[["sse_half", "sse_full", "sse_eb"]].mean()
        cs = per.index.values
        boot = []
        for _ in range(N_BOOT):
            s = per.loc[rng.choice(cs, len(cs), replace=True)].sum()
            boot.append((1 - s.sse_full / s.sse_half, 1 - s.sse_eb / s.sse_full))
        boot = np.array(boot)
        s = per.sum()
        out.append(dict(target=t, k=k, countries=len(cs),
                        gain_more_countries=1 - s.sse_full / s.sse_half,
                        gain_more_countries_lo=np.quantile(boot[:, 0], 0.025),
                        gain_more_countries_hi=np.quantile(boot[:, 0], 0.975),
                        gain_labels=1 - s.sse_eb / s.sse_full,
                        gain_labels_lo=np.quantile(boot[:, 1], 0.025),
                        gain_labels_hi=np.quantile(boot[:, 1], 0.975)))
    return pd.DataFrame(out)


if __name__ == "__main__":
    X, T, meta = bench.build_dataset()
    rng = np.random.default_rng(0)
    preds, comps, info = [], [], {}
    for t in TARGETS:
        t0 = time.time()
        P, m_full, m_half = scaling_predictions(t, X, T, meta, rng)
        folds = full_folds(t)
        full = pd.concat([pd.DataFrame(dict(target=t, country=c, m=m_full, rep=0,
                                            dig=f["dig"] if "dig" in f else P[(P.country == c) & (P.m == m_half) & (P.rep == 0)].dig.values,
                                            y=f["y"], p=f["p"])) for c, f in folds.items()])
        P = pd.concat([P, full], ignore_index=True)
        preds.append(P)
        info[t] = (m_half, m_full)
        comps.append(matched_comparison(t, P, folds, m_half, m_full, rng))
        print(t, f"m_half={m_half} m_full={m_full}", f"{time.time()-t0:.0f}s", flush=True)
    P = pd.concat(preds, ignore_index=True)
    P.to_pickle(RES / "country_scaling_preds.pkl")
    S = summarise(P)
    S.to_csv(RES / "country_scaling_summary.csv", index=False)
    M = pd.concat(comps, ignore_index=True)
    G = gains(M, rng)
    G["m_half"] = G.target.map(lambda t: info[t][0])
    G["m_full"] = G.target.map(lambda t: info[t][1])
    G.to_csv(RES / "country_scaling_vs_labels.csv", index=False)
    pd.set_option("display.width", 220)
    print(S.round(3).to_string(index=False))
    print(G.round(3).to_string(index=False))
