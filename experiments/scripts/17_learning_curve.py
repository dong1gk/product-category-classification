"""Accuracy vs labels per category, using NOT fine-tuned encoders so held-back labels cannot leak through training."""
from common import *
rows = []
for nm in ("small", "base"):
    v = vectors(nm)
    for k in (0, 1, 2, 3, 4):
        for seed in range(3 if 0 < k < 4 else 1):
            o = np.random.default_rng(seed).permutation(fit); c = pd.Series(Y[o]).groupby(Y[o]).cumcount().to_numpy(); r = o[c < k] if k else o[:0]
            q = ranks(v["test"] @ prototypes(v, r).T if k else v["test"] @ v["cats"].T, YT); rows.append({"encoder": nm, "max_labels_per_category": k, "labels": len(r), "seed": seed, "acc": float((q < 1).mean()), "recall@50": float((q < 50).mean())})
d = pd.DataFrame(rows); d.to_csv(f"{RES}/learning_curve.csv", index=False); dump("learning_curve", rows); print(d.groupby(["encoder", "max_labels_per_category"])[["labels", "acc", "recall@50"]].mean().round(4))
