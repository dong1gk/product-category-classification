"""Shared loading, split, prototype classifier and calibration (same logic as 03_experiment.py, on CPU).
Note: `t` multiplies the similarity, so it is an inverse temperature (alpha = 1/T). Set CACHE to the folder with the parquet and emb_*.npz files."""
import os, json, numpy as np, pandas as pd
HERE = os.path.dirname(os.path.abspath(__file__)); CACHE = os.environ.get("CACHE", os.path.join(HERE, "../../cache")); RES = os.path.join(HERE, "../results"); FIG = os.path.join(HERE, "../figures")
tr, te = (pd.read_parquet(f"{CACHE}/{s}.parquet") for s in ("train", "test"))
cats = sorted(set(tr.ground_truth_category) | set(te.ground_truth_category)); ix = {c: i for i, c in enumerate(cats)}
Y = tr.ground_truth_category.map(ix).to_numpy(); YT = te.ground_truth_category.map(ix).to_numpy()
perm = np.random.default_rng(0).permutation(len(tr)); val, cal, fit = perm[:3000], perm[3000:6000], perm[6000:]
parents = {" > ".join(c.split(" > ")[:i]) for c in cats for i in range(1, c.count(" > ") + 1)}
is_leaf = np.array([c not in parents for c in cats])            # leaf relative to labels seen in this dataset
nz = lambda a: a / np.maximum(np.linalg.norm(a, axis=1, keepdims=True), 1e-12)

def vectors(name):
    e = np.load(f"{CACHE}/emb_{name}.npz"); mu = e["train"][fit].mean(0)
    return {k: nz(e[k] - mu) for k in ("train", "test", "cats")}
def prototypes(v, rows=None):
    rows = fit if rows is None else rows
    p = np.zeros_like(v["cats"]); np.add.at(p, Y[rows], v["train"][rows]); return nz(nz(p) + v["cats"])
def scores(name, names_only=False):
    """cosine scores for val/cal/test. v1 model selection chose epoch 0, i.e. prototypes with no trained head."""
    v = vectors(name); W = v["cats"] if names_only else prototypes(v)
    return {"val": v["train"][val] @ W.T, "cal": v["train"][cal] @ W.T, "test": v["test"] @ W.T}
def ranks(s, y): return (s > s[np.arange(len(y)), y][:, None]).sum(1)
def logsoftmax(z):
    m = z.max(1, keepdims=True); z = z - m; return z - np.log(np.exp(z).sum(1, keepdims=True))
def temperature(s, y):
    ts = np.geomspace(3, 100, 60); r = np.arange(len(y)); return float(ts[np.argmin([-logsoftmax(t * s)[r, y].mean() for t in ts])])
def conf(s, t): p = np.exp(logsoftmax(t * s)); return p.max(1), p.argmax(1)
def boot(x, n=2000, seed=0):
    """95% percentile bootstrap CI of a mean over products"""
    r = np.random.default_rng(seed); x = np.asarray(x, float); return [float(v) for v in np.percentile([x[r.integers(0, len(x), len(x))].mean() for _ in range(n)], [2.5, 97.5])]
def dump(name, obj): json.dump(obj, open(f"{RES}/{name}.json", "w"), indent=1, ensure_ascii=False)
