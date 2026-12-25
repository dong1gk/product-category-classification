"""Which confidence signal routes best? Calibration quality and routing quality are reported separately."""
from common import *
from sklearn.metrics import roc_auc_score
A, B = scores("small_ft"), scores("base_ft"); E = {k: .3 * A[k] + .7 * B[k] for k in A}; T = temperature(A["cal"], Y[cal]); y = {"cal": Y[cal], "test": YT}
def sig(s, t):
    lp = logsoftmax(t * s); p = np.exp(lp); q = -np.partition(-p, 1, 1)[:, :2]; c = -np.partition(-s, 1, 1)[:, :2]
    return {"max_prob": p.max(1), "neg_entropy": (p * lp).sum(1), "prob_margin": q[:, 0] - q[:, 1], "cosine_margin": c[:, 0] - c[:, 1], "raw_cosine": c[:, 0]}
def ece(p, ok): b = np.minimum((p * 15).astype(int), 14); return float(sum(abs(p[b == k].mean() - ok[b == k].mean()) * (b == k).mean() for k in range(15) if (b == k).any()))
def area(s, a, b, i=None):                       # mean gain over expected random routing across all escalation shares
    if i is not None: s, a, b = s[i], a[i], b[i]
    d = (b.astype(int) - a)[np.argsort(s, kind="stable")]; n = len(d); return float((np.cumsum(d) / n - np.arange(1, n + 1) / n * d.mean()).mean())
rows = []; keep = {}
for tn, t in (("untuned T=1 (raw cosine as logit)", 1.), ("training scale T=20", 20.), ("tuned on calibration", T)):
    for sp in ("cal", "test"):
        a, b = A[sp].argmax(1) == y[sp], E[sp].argmax(1) == y[sp]; S = sig(A[sp], t)
        for k, s in S.items():
            rows.append({"temperature": tn, "t": t, "split": sp, "signal": k, "routing_area": area(s, a, b), "auroc_small_correct": float(roc_auc_score(a, s)), "ece": ece(s, a) if k == "max_prob" else None})
            if sp == "test": keep[tn, k] = s
a, b = A["test"].argmax(1) == YT, E["test"].argmax(1) == YT; n = len(a); r = np.random.default_rng(0); I = [r.integers(0, n, n) for _ in range(1000)]; ref = keep["tuned on calibration", "max_prob"]; bs0 = np.array([area(ref, a, b, i) for i in I]); cmp = {}
for k in ("neg_entropy", "prob_margin", "cosine_margin"): d = np.array([area(keep["tuned on calibration", k], a, b, i) for i in I]) - bs0; cmp[k + " minus max_prob"] = [float(d.mean()), *map(float, np.percentile(d, [2.5, 97.5]))]
cmp["max_prob area ci"] = list(map(float, np.percentile(bs0, [2.5, 97.5])))
dump("routing_signals", {"tuned_T": T, "rows": rows, "paired_comparison": cmp}); pd.DataFrame(rows).to_csv(f"{RES}/routing_signals.csv", index=False); print(pd.DataFrame(rows).round(4).to_string()); print(cmp)
