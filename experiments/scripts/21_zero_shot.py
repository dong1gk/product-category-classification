"""True zero-shot (category paths only) vs frozen encoder + labelled prototypes vs fine-tuned + prototypes, at equal input.
'centered' subtracts the mean of UNLABELLED fitting products from products and categories. Also: do cold-start (no-label) routing signals work?"""
from common import *
from sklearn.metrics import roc_auc_score
E = {("small", "title"): ("small", "small_ft"), ("small", "title+desc"): ("small_desc_raw", "small_desc_ft_s0"), ("base", "title"): ("base_title_raw", "base_title_ft_s0"), ("base", "title+desc"): ("base", "base_ft")}
rows, Rk, keep = [], {}, {}
def add(z, i, setting, s, upd, lab):
    r = ranks(s, YT); Rk[z, i, setting] = r; rows.append({"encoder": z, "input": i, "setting": setting, "encoder_weights_updated": upd, "labelled_examples_used": lab, "category_names_used": True, "top1": float((r < 1).mean()), **{f"recall@{K}": float((r < K).mean()) for K in (20, 50, 100)}})
for (z, i), (raw, ft) in E.items():
    e = np.load(f"{CACHE}/emb_{raw}.npz"); add(z, i, "zero-shot, uncentered", nz(e["test"]) @ nz(e["cats"]).T, False, False)
    v = vectors(raw); s = v["test"] @ v["cats"].T; add(z, i, "zero-shot, centered", s, False, False); keep[z, i] = s
    add(z, i, "frozen + prototypes", v["test"] @ prototypes(v).T, False, True); v = vectors(ft); add(z, i, "fine-tuned + prototypes", v["test"] @ prototypes(v).T, True, True)
d = {}
for st in ("zero-shot, uncentered", "zero-shot, centered", "frozen + prototypes", "fine-tuned + prototypes"):
    for K in (1, 50):
        for nm, a, b in (("base - small | title", ("base", "title"), ("small", "title")), ("base - small | title+desc", ("base", "title+desc"), ("small", "title+desc")), ("desc | small", ("small", "title+desc"), ("small", "title")), ("desc | base", ("base", "title+desc"), ("base", "title"))):
            x = (Rk[(*a, st)] < K).astype(int) - (Rk[(*b, st)] < K); d[f"{st} | {nm} | @{K}"] = [float(x.mean()), *boot(x, 1000)]
# cold-start routing: zero-shot base with description; no labels needed for the first three signals
s = keep["base", "title+desc"]; ok = s.argmax(1) == YT; c = -np.partition(-s, 1, 1)[:, :2]; agree = s.argmax(1) == keep["small", "title+desc"].argmax(1); R50 = Rk["base", "title+desc", "zero-shot, centered"] < 50
sig = {"top1 cosine": c[:, 0], "cosine margin (1st-2nd)": c[:, 0] - c[:, 1], "agreement with second encoder": agree.astype(float), "agreement, then margin": agree + (c[:, 0] - c[:, 1])}
cold = {k: {"auroc_top1_correct": float(roc_auc_score(ok, v)), "acc_lowest_30": float(ok[np.argsort(v, kind="stable")[:round(.3 * len(v))]].mean()), "acc_highest_30": float(ok[np.argsort(-v, kind="stable")[:round(.3 * len(v))]].mean()), "auroc_label_in_top50": float(roc_auc_score(R50, v))} for k, v in sig.items()}
cold["agreement split"] = {"share_agree": float(agree.mean()), "acc_agree": float(ok[agree].mean()), "acc_disagree": float(ok[~agree].mean())}
dump("zero_shot", {"rows": rows, "paired": d, "cold_start_routing": cold}); pd.DataFrame(rows).to_csv(f"{RES}/zero_shot.csv", index=False)
print(pd.DataFrame(rows).drop(columns=["category_names_used"]).round(4).to_string()); [print(k, np.round(v, 4)) for k, v in d.items()]; print(json.dumps(cold, indent=1))
