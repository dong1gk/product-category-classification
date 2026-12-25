"""Dataset audit. usage: 11_dataset_audit.py TAXONOMY_DIR (holds categories.<version>.txt.gz from official releases)"""
import sys, glob, gzip, re
from common import *
from sklearn.feature_extraction.text import TfidfVectorizer
d = {"union_categories": len(cats), "train_categories": int(len(set(Y))), "test_categories": int(len(set(YT))), "fit_categories": int(len(set(Y[fit])))}
seen = np.isin(np.arange(len(cats)), Y[fit]); d["absent_from_fit"] = int((~seen).sum()); d["test_products_absent_from_fit"] = float((~seen[YT]).mean())
d["test_only_categories"] = int(len(set(YT) - set(Y))); d["fit_examples_per_category"] = {int(k): int(v) for k, v in pd.Series(np.bincount(Y[fit], minlength=len(cats))).value_counts().sort_index().items()}
d["test_examples_per_category"] = {int(k): int(v) for k, v in pd.Series(np.bincount(YT, minlength=len(cats))).value_counts().sort_index().items()}
S, L = set(cats), []
for f in sorted(glob.glob(sys.argv[1] + "/categories.*.txt.gz")):
    v = f.split("categories.")[1][:-7]; T = {l.split(" : ", 1)[1].strip() for l in gzip.open(f, "rt", encoding="utf-8") if " : " in l and not l.startswith("#")}
    par = {" > ".join(c.split(" > ")[:i]) for c in T for i in range(1, c.count(" > ") + 1)}; lf = T - par
    L.append({"version": v, "official_total": len(T), "official_leaves": len(lf), "labels_found": len(S & T), "labels_missing": len(S - T), "official_not_in_labels": len(T - S), "labels_that_are_official_leaves": len(S & lf), "test_products_with_official_leaf_label": float(np.mean([cats[y] in lf for y in YT]))})
d["taxonomy_match"] = L; d["nonleaf_within_labels"] = int((~is_leaf).sum()); d["test_products_nonleaf_within_labels"] = float((~is_leaf[YT]).mean())
norm = lambda s: s.str.lower().str.replace(r"\W+", " ", regex=True).str.strip()
a, b = norm(tr.product_title), norm(te.product_title); af, bf = norm(tr.product_title + " " + tr.product_description.str[:800]), norm(te.product_title + " " + te.product_description.str[:800])
same = b.isin(set(a.iloc[fit])).to_numpy(); d["exact_title_dup"] = float(same.mean()); d["exact_text_dup"] = float(bf.isin(set(af.iloc[fit])).mean())
V = TfidfVectorizer(analyzer="char_wb", ngram_range=(3, 4), min_df=2, max_features=60000, sublinear_tf=True, dtype=np.float32); XF = V.fit_transform(a.iloc[fit]); XT = V.transform(b)
mx = np.concatenate([np.asarray((XT[i:i + 1000] @ XF.T).max(1).todense()).ravel() for i in range(0, XT.shape[0], 1000)])
near = mx >= .9; d["near_dup_title_cos>=.9"] = float(near.mean())
r = ranks(scores("small_ft")["test"], YT) < 1; d["small_acc_all"] = float(r.mean()); d["small_acc_without_near_dups"] = float(r[~near].mean()); d["small_acc_leaf_only"] = float(r[is_leaf[YT]].mean()); d["small_acc_nonleaf"] = float(r[~is_leaf[YT]].mean())
dump("dataset_audit", d); print(json.dumps(d, indent=1))
