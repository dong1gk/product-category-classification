"""P(correct category in top-K | product escalated). Exploratory: test set was already viewed in v1."""
from common import *
KS = [1, 5, 10, 20, 50, 100, 200, 500]
A, B = scores("small_ft"), scores("base_ft"); E = {k: .3 * A[k] + .7 * B[k] for k in A}      # weight .3 chosen on val in v1
t = temperature(A["cal"], Y[cal]); pc, _ = conf(A["cal"], t); pt, _ = conf(A["test"], t); o = np.argsort(pt, kind="stable"); n = len(pt)
R = {"small": ranks(A["test"], YT), "base": ranks(B["test"], YT), "ensemble": ranks(E["test"], YT)}
low = lambda f: np.isin(np.arange(n), o[:round(f * n)])
G = {"all": np.ones(n, bool), **{f"lowest_{int(f*100)}": low(f) for f in (.1, .2, .3, .5, .8)}, "highest_20": ~low(.8)}
rows = []
def add(gname, m, how, gen):
    r = R[gen][m]; d = {"group": gname, "selection": how, "generator": gen, "n": int(m.sum()), "top1_acc": float((r < 1).mean())}
    for K in KS[1:]: h = r < K; d[f"recall@{K}"] = float(h.mean()); d[f"recall@{K}_ci"] = boot(h, 1000)
    rows.append(d)
for g, m in G.items():
    for gen in R: add(g, m, "test rank", gen)
    add(g + "|leaf_label_only", m & is_leaf[YT], "test rank", "small")
for f in (.1, .2, .3, .5, .8): add(f"lowest_{int(f*100)}", pt < np.quantile(pc, f), "threshold from calibration split", "small")
# ceiling for the whole system if a perfect reader picked from the shortlist of escalated products
ceil = [{"escalated": f, "K": K, "generator": gen, "system_ceiling": float(np.where(low(f), R[gen] < K, R["small"] < 1).mean())} for f in (.2, .5, .8, 1.) for K in KS[3:] for gen in R]
dump("conditional_recall", {"temperature": t, "rows": rows, "perfect_reader_ceiling": ceil}); pd.DataFrame(rows).to_csv(f"{RES}/conditional_recall.csv", index=False)
pd.set_option("display.width", 220); d = pd.DataFrame(rows); print(d[[c for c in d if not c.endswith("_ci")]].round(3).to_string()); print(pd.DataFrame(ceil).pivot_table(index=["escalated", "generator"], columns="K", values="system_ceiling").round(3))
