"""Cascade at every 5%: fixed/introduced errors, CIs. Computed from predictions.csv and re-derived from embeddings."""
from math import comb
from common import *
p = pd.read_csv(os.path.join(HERE, "../results/predictions.csv")); assert (p.truth.to_numpy() == te.ground_truth_category.to_numpy()).all()
a = (p.cheap_pred == p.truth).to_numpy(); b = (p.rich_pred == p.truth).to_numpy(); cf = p.cheap_conf.to_numpy(); n = len(p); o = np.argsort(cf, kind="stable")
A, B = scores("small_ft"), scores("base_ft"); R = .3 * A["test"] + .7 * B["test"]; t = temperature(A["cal"], Y[cal]); cf2, ia = conf(A["test"], t)
a2, b2 = ia == YT, R.argmax(1) == YT; o2 = np.argsort(cf2, kind="stable"); full = b.mean() - a.mean(); rng = np.random.default_rng(0); idx = [rng.integers(0, n, n) for _ in range(2000)]
rows, prev = [], a.mean()
for i in range(21):
    f = i / 20; k = round(f * n); m = np.zeros(n, bool); m[o[:k]] = True; x = np.where(m, b, a).astype(float); m2 = np.zeros(n, bool); m2[o2[:k]] = True
    acc = x.mean(); g = x - ((1 - f) * a + f * b); assert abs(acc - np.where(m2, b2, a2).mean()) < 5e-4, (f, acc)
    rows.append({"share": f, "n_escalated": k, "cascade_acc": acc, "random_expected_acc": a.mean() + f * full, "gain_over_random": g.mean(), "gain_ci": [float(v) for v in np.percentile([g[j].mean() for j in idx], [2.5, 97.5])],
                 "fixed": int((m & ~a & b).sum()), "introduced": int((m & a & ~b).sum()), "net": int((m & ~a & b).sum() - (m & a & ~b).sum()), "share_of_full_gain": (acc - a.mean()) / full, "marginal_acc_per_1000": (acc - prev) / (n * .05 / 1000) if i else None}); prev = acc
def pair(f):
    k = round(f * n); m = np.zeros(n, bool); m[o[:k]] = True; x = np.where(m, b, a).astype(int) - b.astype(int); w, l = int((x == 1).sum()), int((x == -1).sum()); N = w + l
    return {"share": f, "minus_full": float(x.mean()), "ci": [float(v) for v in np.percentile([x[j].mean() for j in idx], [2.5, 97.5])], "wins": w, "losses": l, "mcnemar_exact_p": min(1., 2 * sum(comb(N, q) for q in range(min(w, l) + 1)) / 2 ** N) if N else 1.}
dec = [{"confidence_decile": q + 1, "conf_range": [float(cf[g].min()), float(cf[g].max())], "n": len(g), "small_acc": float(a[g].mean()), "ensemble_acc": float(b[g].mean()), "fixed": int((~a[g] & b[g]).sum()), "introduced": int((a[g] & ~b[g]).sum())} for q, g in enumerate(np.array_split(o, 10))]
dump("cascade_analysis", {"rows": rows, "vs_full_escalation": [pair(f) for f in (.5, .7, .8, .85, .9)], "deciles": dec, "max_abs_diff_between_two_calculations": "asserted < 0.0005 at every share"}); pd.DataFrame(rows).to_csv(f"{RES}/cascade_analysis.csv", index=False)
print(pd.DataFrame(rows).drop(columns="gain_ci").round(4).to_string()); print([pair(f) for f in (.5, .7, .8, .85, .9)]); print(pd.DataFrame(dec).round(3).to_string())
