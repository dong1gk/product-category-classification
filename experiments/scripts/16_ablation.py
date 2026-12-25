"""Ablation (encoder size x input x fine-tuning), ensemble weights and training seeds. Weights chosen on validation."""
from common import *
rows, S = [], {}
def add(label, s, **k):
    r = ranks(s["test"], YT); h = r < 1; rows.append({"run": label, **k, "val_acc": float((ranks(s["val"], Y[val]) < 1).mean()), "test_acc": float(h.mean()), "ci": boot(h, 1000), "recall@20": float((r < 20).mean()), "recall@50": float((r < 50).mean())}); return h
F = {("small", "title", 0): "small_title_raw_v1", ("small", "desc", 0): "small_desc_raw", ("base", "title", 0): "base_title_raw", ("base", "desc", 0): "base_desc_raw_v1", ("small", "title", 1): "small_ft", ("small", "desc", 1): "small_desc_ft_s0", ("base", "title", 1): "base_title_ft_s0", ("base", "desc", 1): "base_ft"}
H = {}
for (z, m, ft), f in F.items(): H[z, m, ft] = add(f"{z}/{m}/{'ft' if ft else 'raw'}", scores({"small_title_raw_v1": "small", "base_desc_raw_v1": "base"}.get(f, f)), size=z, input=m, finetuned=ft)
def diff(a, b): d = H[a].astype(int) - H[b].astype(int); return [float(d.mean()), *boot(d, 1000)]
eff = {}
for ft in (0, 1):
    n = "ft" if ft else "raw"
    for z in ("small", "base"): eff[f"add description | {z} {n}"] = diff((z, "desc", ft), (z, "title", ft))
    for m in ("title", "desc"): eff[f"small->base | {m} {n}"] = diff(("base", m, ft), ("small", m, ft))
for z in ("small", "base"):
    for m in ("title", "desc"): eff[f"fine-tune | {z} {m}"] = diff((z, m, 1), (z, m, 0))
seeds = []
for sd in (0, 1, 2):
    A, B = scores("small_ft" if sd == 0 else f"small_title_ft_s{sd}"), scores("base_ft" if sd == 0 else f"base_desc_ft_s{sd}")
    ws = [round(w, 1) for w in np.linspace(0, 1, 11)]; va = [float((ranks(w * A["val"] + (1 - w) * B["val"], Y[val]) < 1).mean()) for w in ws]; w = ws[int(np.argmax(va))]
    E = w * A["test"] + (1 - w) * B["test"]; a, b, e = (ranks(x, YT) < 1 for x in (A["test"], B["test"], E)); t = temperature(A["cal"], Y[cal]); p, _ = conf(A["test"], t); o = np.argsort(p, kind="stable"); n = len(o)
    d = {"seed": sd, "small": float(a.mean()), "base": float(b.mean()), "ensemble": float(e.mean()), "w_small": w, "T": t}
    for f in (.2, .5): m = np.zeros(n, bool); m[o[:round(f * n)]] = True; x = np.where(m, e, a); g = x - ((1 - f) * a + f * e); d.update({f"cascade@{f}": float(x.mean()), f"gain_over_random@{f}": float(g.mean()), f"gain_ci@{f}": boot(g, 1000), f"share_of_gain@{f}": float((x.mean() - a.mean()) / (e.mean() - a.mean()))})
    lo = np.isin(np.arange(n), o[:round(.2 * n)]); d["small_recall@20|lowest20"] = float((ranks(A["test"], YT)[lo] < 20).mean()); d["base_recall@20|lowest20"] = float((ranks(B["test"], YT)[lo] < 20).mean())
    if sd == 0: d["weights_test_exploratory"] = {str(w_): float((ranks(w_ * A["test"] + (1 - w_) * B["test"], YT) < 1).mean()) for w_ in ws}; d["ensemble_minus_base"] = [float((e.astype(int) - b).mean()), *boot(e.astype(int) - b, 1000)]
    seeds.append(d)
dump("ablation", {"rows": rows, "paired_effects": eff, "seeds": seeds}); pd.DataFrame(rows).to_csv(f"{RES}/ablation.csv", index=False); pd.DataFrame(seeds).to_csv(f"{RES}/seeds.csv", index=False)
print(pd.DataFrame(rows).round(4).to_string()); [print(k, np.round(v, 4)) for k, v in eff.items()]; print(json.dumps(seeds, indent=1))
