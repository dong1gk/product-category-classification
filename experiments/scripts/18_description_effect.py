"""Is the 'larger model' effect really the description? Exploratory: added after 16_ablation.py. Groups use the title-only small model's confidence, as elsewhere."""
from common import *
names = {"small_title_ft": "small_ft", "small_desc_ft": "small_desc_ft_s0", "base_title_ft": "base_title_ft_s0", "base_desc_ft": "base_ft", "small_desc_raw": "small_desc_raw", "base_desc_raw": "base"}
S = {k: scores(v) for k, v in names.items()}; R = {k: ranks(s["test"], YT) for k, s in S.items()}; n = len(YT)
def order(k): p, _ = conf(S[k]["test"], temperature(S[k]["cal"], Y[cal])); return np.argsort(p, kind="stable")
o = order("small_title_ft"); G = {"all": np.arange(n), "lowest_50": o[:round(.5 * n)], "lowest_20": o[:round(.2 * n)]}
rows = [{"group": g, "model": k, "n": len(i), "top1": float((r[i] < 1).mean()), **{f"recall@{K}": float((r[i] < K).mean()) for K in (20, 50, 100)}} for g, i in G.items() for k, r in R.items()]
d = lambda a, b, g, K: (lambda x: [float(x.mean()), *boot(x, 1000)])((R[a][G[g]] < K).astype(int) - (R[b][G[g]] < K))
eff = {f"{a} - {b} | {g} | R@{K}": d(a, b, g, K) for g in G for K in (20, 50) for a, b in (("small_desc_ft", "small_title_ft"), ("base_title_ft", "small_title_ft"), ("base_desc_ft", "small_desc_ft"), ("base_desc_raw", "small_desc_raw"))}
# same input for both stages: does escalating still help?
A, B = S["small_desc_ft"], S["base_desc_ft"]; ws = [round(w, 1) for w in np.linspace(0, 1, 11)]
va = [float((ranks(w * A["val"] + (1 - w) * B["val"], Y[val]) < 1).mean()) for w in ws]; w = ws[int(np.argmax(va))]
a = R["small_desc_ft"] < 1; e = ranks(w * A["test"] + (1 - w) * B["test"], YT) < 1; q = order("small_desc_ft"); cas = []
for f in (0, .1, .2, .3, .5, .7, 1):
    m = np.zeros(n, bool); m[q[:round(f * n)]] = True; x = np.where(m, e, a); g = x - ((1 - f) * a + f * e)
    cas.append({"share": f, "acc": float(x.mean()), "gain_over_random": float(g.mean()), "ci": boot(g, 1000), "fixed": int((x & ~a).sum()), "introduced": int((a & ~x).sum())})
dump("description_effect", {"rows": rows, "paired_effects": eff, "same_input_cascade": {"w_small": w, "ensemble_minus_small": [float((e.astype(int) - a).mean()), *boot(e.astype(int) - a, 1000)], "rows": cas}})
pd.DataFrame(rows).to_csv(f"{RES}/description_effect.csv", index=False)
print(pd.DataFrame(rows).round(3).to_string()); [print(k, np.round(v, 3)) for k, v in eff.items()]; print("w", w); print(pd.DataFrame(cas).round(4).to_string())
