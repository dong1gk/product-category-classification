"""Train cheap/rich classifiers, calibrate, simulate escalation. usage: 03_experiment.py DATA_DIR OUT_DIR [_ft]"""
import sys, json, numpy as np, pandas as pd, torch, torch.nn.functional as F
D, OUT = sys.argv[1:3]; SUF = sys.argv[3] if len(sys.argv) > 3 else ""
dev = "mps" if torch.backends.mps.is_available() else "cpu"
tr, te = (pd.read_parquet(f"{D}/{s}.parquet") for s in ("train", "test"))
cats = sorted(set(tr.ground_truth_category) | set(te.ground_truth_category)); ix = {c: i for i, c in enumerate(cats)}
Y, YT = tr.ground_truth_category.map(ix).values, te.ground_truth_category.map(ix).values
perm = np.random.default_rng(0).permutation(len(tr))
val, cal, fit = perm[:3000], perm[3000:6000], perm[6000:]   # val: model choice, cal: temperature+threshold
T = lambda a: torch.tensor(a, device=dev)

def train(size, seed=0):
    e = np.load(f"{D}/emb_{size}{SUF}.npz"); mu = e["train"][fit].mean(0)
    nz = lambda a: F.normalize(T(a - mu), dim=1)
    X, XT, C = nz(e["train"]), nz(e["test"]), nz(e["cats"])
    xf, yf = X[T(fit)], T(Y[fit]); acc = lambda W, i, y: (( X[T(i)] @ F.normalize(W, dim=1).T).argmax(1) == T(y)).float().mean().item()
    zero = (XT @ C.T).argmax(1).cpu().numpy()                 # no labels: match category name only
    proto = torch.zeros_like(C).index_add_(0, yf, xf)
    best = (-1,)
    for lr in (1e-4, 1e-3):
        torch.manual_seed(seed); W = (F.normalize(proto, dim=1) + C).clone().requires_grad_(True)
        opt = torch.optim.Adam([W], lr=lr)
        for ep in range(12):
            a = acc(W.detach(), val, Y[val])
            if a > best[0]: best = (a, lr, ep, W.detach().clone())
            for b in torch.randperm(len(yf)).to(dev).split(512):
                loss = F.cross_entropy(20 * xf[b] @ F.normalize(W, dim=1).T, yf[b]); opt.zero_grad(); loss.backward(); opt.step()
    W = F.normalize(best[3], dim=1); print(size, "val acc %.4f lr %s epoch %d" % best[:3], flush=True)
    return {"val": X[T(val)] @ W.T, "cal": X[T(cal)] @ W.T, "test": XT @ W.T}, zero, best[:3]

def temp(l, y):
    ts = np.geomspace(3, 100, 60); return float(ts[np.argmin([F.cross_entropy(t * l, y).item() for t in ts])])
def ece(p, ok, n=15):
    b = np.minimum((p * n).astype(int), n - 1); return float(sum(abs(p[b == k].mean() - ok[b == k].mean()) * (b == k).mean() for k in range(n) if (b == k).any()))
A, zA, cfgA = train("small"); B, zB, cfgB = train("base")
yv, yc, yt = T(Y[val]), T(Y[cal]), T(YT)
w = max(np.linspace(0, 1, 11), key=lambda w: ((w * A["val"] + (1 - w) * B["val"]).argmax(1) == yv).float().mean().item())
R = {k: w * A[k] + (1 - w) * B[k] for k in A}                  # rich stage reuses the cheap score
res = {"n": {"fit": len(fit), "val": len(val), "cal": len(cal), "test": len(te), "classes": len(cats)}, "blend_weight_cheap": float(w), "cfg": [cfgA, cfgB]}
P = {}
for n, M in (("cheap", A), ("rich_alone", B), ("rich", R)):
    t = temp(M["cal"], yc); d = {}
    for s, y in (("cal", yc), ("test", yt)):
        p, i = F.softmax(t * M[s], 1).max(1); d[s] = (p.cpu().numpy(), i.cpu().numpy(), (i == y).cpu().numpy())
    rank = (M["test"] > M["test"].gather(1, yt[:, None])).sum(1).cpu().numpy()
    P[n] = d; res[n] = {"acc": float(d["test"][2].mean()), "ece": ece(d["test"][0], d["test"][2]), "recall": {k: float((rank < k).mean()) for k in (1, 5, 10, 20, 50, 100)}}
res["zero_shot_acc"] = {"cheap": float((zA == YT).mean()), "rich": float((zB == YT).mean())}
lv = lambda i, d: " > ".join(cats[i].split(" > ")[:d])
for n in ("cheap", "rich"):
    i = P[n]["test"][1]; res[n]["top_level_acc"] = float(np.mean([lv(a, 1) == lv(b, 1) for a, b in zip(i, YT)]))
    res[n]["same_branch_acc"] = float(np.mean([cats[a] == cats[b] or cats[a].startswith(cats[b] + " > ") or cats[b].startswith(cats[a] + " > ") for a, b in zip(i, YT)]))
p, _, ca = P["cheap"]["test"]; cr = P["rich"]["test"][2]; o = np.argsort(p); n = len(p); rng = np.random.default_rng(1)
curve = []
for f in np.linspace(0, 1, 21):
    m = np.zeros(n, bool); m[o[:round(f * n)]] = True
    curve.append((float(f), float(np.where(m, cr, ca).mean()), float((1 - f) * ca.mean() + f * cr.mean())))
res["curve_share_cascade_random"] = curve
res["gain20_minus_random_ci95"] = []
m = np.zeros(n, bool); m[o[:round(.2 * n)]] = True
g = np.where(m, cr, ca) - (.8 * ca + .2 * cr); bs = [g[rng.integers(0, n, n)].mean() for _ in range(2000)]
res["gain20_minus_random_ci95"] = [float(g.mean()), *map(float, np.percentile(bs, [2.5, 97.5]))]
res["auto_accept"] = []
for name in ("cheap", "rich"):
    pc, _, oc = P[name]["cal"]; pt, _, ot = P[name]["test"]; q = np.argsort(-pc); prec = np.cumsum(oc[q]) / np.arange(1, len(q) + 1)
    for target in (.7, .8, .9, .95):
        k = np.where((prec >= target) & (np.arange(len(q)) >= 49))[0]
        if len(k): th = pc[q][k[-1]]; a = pt >= th; res["auto_accept"].append({"model": name, "target": target, "threshold": float(th), "test_coverage": float(a.mean()), "test_precision": float(ot[a].mean())})
        else: res["auto_accept"].append({"model": name, "target": target, "threshold": None})
json.dump(res, open(f"{OUT}/results.json", "w"), indent=1)
pd.DataFrame({"title": te.product_title, "truth": te.ground_truth_category, "cheap_pred": [cats[i] for i in P["cheap"]["test"][1]], "cheap_conf": p, "rich_pred": [cats[i] for i in P["rich"]["test"][1]], "rich_conf": P["rich"]["test"][0]}).to_csv(f"{OUT}/predictions.csv", index=False)
print(json.dumps(res, indent=1))
