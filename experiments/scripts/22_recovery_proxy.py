"""When the right category is missing from the first list, which label-free second search brings it back? No LLM involved.
First list: zero-shot base encoder, title+description, top 50. 'Added' = new candidates per product. Exploratory."""
from common import *
from sklearn.feature_extraction.text import CountVectorizer
import scipy.sparse as sp
def zs(n): v = vectors(n); return v["test"] @ v["cats"].T
B = zs("base"); n = len(YT); top = lambda s, K: np.argpartition(-s, K, 1)[:, :K]
def mask(s, K): m = np.zeros(s.shape, bool); np.put_along_axis(m, top(s, K), True, 1); return m
first = mask(B, 50); hit = first[np.arange(n), YT]; miss = ~hit; order_ = np.argsort(-B, 1)[:, :50]
docs = [c.replace(" > ", " ") + " " + " ".join([c.split(" > ")[-1]] * 3) for c in cats]
def bm25(q, k1=1.2, b=.5):
    V = CountVectorizer(token_pattern=r"(?u)\b\w+\b", dtype=np.float32); D = V.fit_transform(docs).tocoo(); N = len(docs); dl = np.asarray(D.sum(1)).ravel(); df = np.bincount(D.col, minlength=D.shape[1]); idf = np.log(1 + (N - df + .5) / (df + .5))
    W = sp.csr_matrix((idf[D.col] * D.data * (k1 + 1) / (D.data + k1 * (1 - b + b * dl[D.row] / dl.mean())), (D.row, D.col)), shape=D.shape).T.tocsr(); X = V.transform(q); X.data[:] = 1; return (X @ W).toarray().astype("float32")
def lvl(d): p = [" > ".join(c.split(" > ")[:d]) for c in cats]; u = {x: i for i, x in enumerate(dict.fromkeys(p))}; return np.array([u[x] for x in p])
L1, L2, L3 = lvl(1), lvl(2), lvl(3)
def branches(L, k):                              # nominate the k branches that hold most of the first list (rank-weighted), then rank inside their union
    w = 1 / (10 + np.arange(50)); out = np.zeros((n, L.max() + 1), np.float32); np.add.at(out, (np.arange(n)[:, None], L[order_]), w); t = np.argsort(-out, 1)[:, :k]; ok = np.zeros(out.shape, bool); np.put_along_axis(ok, t, True, 1); return ok
def within(L, k, K): a = branches(L, k)[:, L]; s = np.where(first | ~a, -9., B); return mask(s, K) & a & ~first
S = {"same encoder, next 50 (K=100)": mask(np.where(first, -9., B), 50), "second encoder (small), top 50": mask(zs("small_desc_raw"), 50), "title-only query, top 50": mask(zs("base_title_raw"), 50), "keyword (names only), top 50": mask(bm25((te.product_title + " " + te.product_description.str[:800]).tolist()), 50),
     "top-3 level-2 branches, 50 more inside": within(L2, 3, 50), "top-3 level-3 branches, 50 more inside": within(L3, 3, 50)}
S["second encoder + keyword"] = S["second encoder (small), top 50"] | S["keyword (names only), top 50"]
S["next 50 + second encoder + keyword"] = S["same encoder, next 50 (K=100)"] | S["second encoder + keyword"]
rows = []
for k, m in S.items():
    m = m & ~first; got = m[np.arange(n), YT][miss]; rows.append({"second_search": k, "avg_added": float(m[miss].sum(1).mean()), "recovered_of_missing": float(got.mean()), "ci": boot(got, 1000), "recall_after": float((hit | m[np.arange(n), YT]).mean())})
br = {f"level{d}": {str(k): {"all": float(x[np.arange(n), L[YT]].mean()), "when_leaf_missing": float(x[np.arange(n), L[YT]][miss].mean())} for k in (1, 3, 5) for x in [branches(L, k)]} for d, L in ((1, L1), (2, L2), (3, L3))}
sizes = {f"level{d}": {"branches": int(L.max() + 1), "median_leaves": float(np.median(np.bincount(L))), "max_leaves": int(np.bincount(L).max())} for d, L in ((1, L1), (2, L2), (3, L3))}
dump("recovery_proxy", {"first_recall@50": float(hit.mean()), "missing_n": int(miss.sum()), "rows": rows, "right_branch_among_top_k": br, "branch_sizes": sizes}); pd.DataFrame(rows).to_csv(f"{RES}/recovery_proxy.csv", index=False)
print(hit.mean(), miss.sum()); print(pd.DataFrame(rows).round(3).to_string()); print(json.dumps(br, indent=0)); print(sizes)
