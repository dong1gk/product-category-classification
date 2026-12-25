"""Candidate generators at an equal budget K. Fusion settings chosen on validation split only."""
import time, itertools, scipy.sparse as sp
from common import *
from sklearn.feature_extraction.text import CountVectorizer, TfidfVectorizer
KS = [10, 20, 50, 100, 200]; cost = {}
def bm25(q_title_only, k1=1.2, b=.5):
    f = lambda d: (d.product_title + ("" if q_title_only else " " + d.product_description.str[:800]))
    docs = [c.replace(" > ", " ") + " " + " ".join([c.split(" > ")[-1]] * 3) for c in cats]; ex = [[] for _ in cats]; txt = f(tr).to_numpy(dtype=object)
    for i in fit: ex[Y[i]].append(txt[i])
    docs = [d + " " + " ".join(e) for d, e in zip(docs, ex)]                       # category name + its fitting examples
    V = CountVectorizer(token_pattern=r"(?u)\b\w+\b", max_df=.3, dtype=np.float32); D = V.fit_transform(docs).tocoo(); N = len(docs)
    dl = np.asarray(D.sum(1)).ravel(); idf = np.log(1 + (N - np.bincount(D.col, minlength=D.shape[1]) + .5) / (np.bincount(D.col, minlength=D.shape[1]) + .5))
    W = sp.csr_matrix((idf[D.col] * D.data * (k1 + 1) / (D.data + k1 * (1 - b + b * dl[D.row] / dl.mean())), (D.row, D.col)), shape=D.shape).T.tocsr()
    def q(d): X = V.transform(f(d)); X.data[:] = 1; return (X @ W).toarray().astype("float32")
    t0 = time.time(); a = q(te); cost["bm25_" + ("title" if q_title_only else "desc")] = (time.time() - t0) / len(te) * 1e3
    return {"val": q(tr.iloc[val]), "test": a}
def order(s, top=500):                                                              # rank matrix, ranks beyond top set to large value
    i = np.argpartition(-s, top, 1)[:, :top]; v = np.take_along_axis(s, i, 1); i = np.take_along_axis(i, np.argsort(-v, 1, kind="stable"), 1)
    r = np.full(s.shape, 5000, np.int16); np.put_along_axis(r, i, np.arange(top, dtype=np.int16)[None].repeat(len(s), 0), 1); return r
S = {}; small = scores("small_ft"); t = temperature(small["cal"], Y[cal]); pt, _ = conf(small["test"], t); o = np.argsort(pt, kind="stable"); n = len(pt)
S["A_prototype_small"] = {k: order(small[k]) for k in ("val", "test")}
x = scores("small_ft", True); S["B_names_small"] = {k: order(x[k]) for k in ("val", "test")}
for nm, f in (("C_bm25_title", True), ("C2_bm25_desc", False)): x = bm25(f); S[nm] = {k: order(x[k]) for k in x}
x = scores("base_ft"); S["R_prototype_base_desc"] = {k: order(x[k]) for k in ("val", "test")}; del x, small
yv = Y[val]; at = lambda r, y: r[np.arange(len(y)), y]
def rrf(names, w, k0, split): return order(sum(np.float32(wi) / (k0 + S[m][split].astype("float32")) for m, wi in zip(names, w)))
combos = {"D_A+B": ["A_prototype_small", "B_names_small"], "D_A+C": ["A_prototype_small", "C_bm25_title"], "D_A+C2": ["A_prototype_small", "C2_bm25_desc"], "D_A+B+C2": ["A_prototype_small", "B_names_small", "C2_bm25_desc"], "D_R+C2": ["R_prototype_base_desc", "C2_bm25_desc"], "D_R+A+C2": ["R_prototype_base_desc", "A_prototype_small", "C2_bm25_desc"]}
chosen, F = {}, {m: at(S[m]["test"], YT) for m in S}
for nm, ms in combos.items():
    grid = [((1.,) + w, k0) for w in itertools.product((.3, .6, 1.), repeat=len(ms) - 1) for k0 in (10, 60)]
    sc = [float((at(rrf(ms, w, k0, "val"), yv) < 50).mean()) for w, k0 in grid]; w, k0 = grid[int(np.argmax(sc))]
    chosen[nm] = {"methods": ms, "weights": w, "k0": k0, "val_recall@50": max(sc)}; F[nm] = at(rrf(ms, w, k0, "test"), YT)
G = {"all": np.ones(n, bool), "lowest_20": np.isin(np.arange(n), o[:round(.2 * n)]), "lowest_50": np.isin(np.arange(n), o[:round(.5 * n)])}; rows = []
for g, m in G.items():
    for nm, r in F.items():
        base = "R_prototype_base_desc" if nm.startswith("D_R") else "A_prototype_small"; d = {"group": g, "method": nm, "n": int(m.sum()), "compared_with": base}
        for K in KS: d[f"recall@{K}"] = float((r[m] < K).mean())
        for K in (20, 50, 100): q = (r[m] < K).astype(int) - (F[base][m] < K).astype(int); d[f"delta@{K}"] = float(q.mean()); d[f"delta@{K}_ci"] = boot(q, 1000)
        rows.append(d)
un = []
for nm, ms in combos.items():
    for K in (20, 50, 100):
        M = [S[m]["test"] < K for m in ms]; U = np.logical_or.reduce(M); size = U.sum(1)
        for g, m in G.items():
            hit = [x[np.arange(n), YT][m] for x in M]; any_ = np.logical_or.reduce(hit)
            un.append({"union": nm, "K_each": K, "group": g, "avg_candidates": float(size[m].mean()), "recall": float(any_.mean()), "extra_tokens_vs_K(~20/cand)": float((size[m].mean() - K) * 20),
                       "only_found_by": {q: float((h & ~np.logical_or.reduce([z for j, z in enumerate(hit) if j != i])).mean()) for i, (q, h) in enumerate(zip(ms, hit))}, "jaccard_first_two": float(((M[0] & M[1])[m].sum(1) / (M[0] | M[1])[m].sum(1)).mean())})
dump("hybrid_candidates", {"chosen_on_validation": chosen, "rows": rows, "union": un, "bm25_ms_per_query_cpu": cost}); pd.DataFrame(rows).to_csv(f"{RES}/hybrid_candidates.csv", index=False); pd.DataFrame(un).to_csv(f"{RES}/candidate_union.csv", index=False)
d = pd.DataFrame(rows); print(json.dumps(chosen)); print(d[[c for c in d if c != "compared_with"]].round(3).to_string()); print(pd.DataFrame([u for u in un if u["K_each"] == 50]).round(3).to_string()); print(cost)
