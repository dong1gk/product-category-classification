"""Single source of truth for every cost, token, quota and staffing number in the submission.
PRICE and QUOTA were read from Google's pages on 2026-12-25. Everything in A is an assumption to be replaced by pilot measurements."""
import json, csv, os
H = os.path.dirname(os.path.abspath(__file__))
PRICE = {"lite": {"model": "gemini-3.1-flash-lite (batch)", "in": .125, "out": .75},                         # USD per 1M tokens; output includes thinking tokens
         "strong": {"model": "gemini-3.8-flash (batch, price from 2027-01-01)", "in": .75, "out": 3.75}, "strong_2026": {"model": "gemini-3.8-flash (batch, until 2026-12-31)", "in": .375, "out": 1.875}}
QUOTA = {"lite": 1e9, "strong": 1e9}      # batch enqueued tokens, Tier 3 (Tier 2: 5e8 / 4e8)
GPU_HOUR_USD = .89                        # RTX 4090, runpod.io/pricing, page dated 2026-12-15
A = dict(products=5_000_000, fx=1400, retry=.05, contingency=.15,
         instr=500, text=600, rep_image=1120, detail_image=560, n_detail=10, detail_image_hi=1120, n_detail_strong=4,   # image tokens: documented per-image values at default(1120) and medium(560)
         per_cand=35, k1=50, k2=100, branch_list=4500, evidence=300, out1=150, out2a=300, out2b=150, out3=500,
         s2=.30, s3=.10, review=.01, audit=5000, human=500, gold=20_000, passes=2, adjudicate=.15, gpu_hours=200, storage=1_000_000)
def tokens(a):
    return {"1 lite: classify": ("lite", a["instr"] + a["text"] + a["rep_image"] + a["k1"] * a["per_cand"], a["out1"]),
            "2a lite: read details, propose branches": ("lite", a["instr"] + a["text"] + a["rep_image"] + a["n_detail"] * a["detail_image"] + a["branch_list"], a["out2a"]),
            "2b lite: re-select": ("lite", a["instr"] + a["text"] + a["rep_image"] + a["evidence"] + a["k2"] * a["per_cand"], a["out2b"]),
            "3 strong: re-select": ("strong", a["instr"] + a["text"] + a["rep_image"] + a["evidence"] + a["n_detail_strong"] * a["detail_image_hi"] + a["k2"] * a["per_cand"], a["out3"])}
def won(a, m, i, o): return (i * PRICE[m]["in"] + o * PRICE[m]["out"]) / 1e6 * a["fx"] * (1 + a["retry"])
def run(kind="D", strong="strong", **kw):
    a = {**A, **kw}; N = a["products"]; t = tokens(a); c = {k: won(a, strong if m == "strong" else m, i, o) for k, (m, i, o) in t.items()}; c1, c2a, c2b, c3 = c.values()
    direct = sum(won(a, strong, i, o) for i, o in ((t["2a lite: read details, propose branches"][1], a["out3"]), (t["2b lite: re-select"][1], a["out3"])))   # same evidence and recovery, done by the strong model
    s2, s3 = max(a["s2"], a["s3"]), a["s3"]
    L = {"A": (N * c1, 0, 0), "B": (N * c1, N * s2 * (c2a + c2b), 0), "C": (N * c1, 0, N * s2 * direct), "D": (N * c1, N * s2 * (c2a + c2b), N * s3 * c3),
         "E": (N * .2 * c1, N * .10 * (c2a + c2b), N * .03 * c3)}[kind]            # E: classifier settles 80%; remaining shares are targets, not estimates
    it = {"llm_stage1": L[0], "llm_stage2": L[1], "llm_strong": L[2], "gpu": a["gpu_hours"] * GPU_HOUR_USD * a["fx"], "storage_preprocess": a["storage"],
          "gold_set": a["gold"] * (a["passes"] + a["adjudicate"]) * a["human"], "auto_accept_audit": a["audit"] * a["human"], "human_review": N * a["review"] * a["human"]}
    it["contingency"] = sum(it.values()) * a["contingency"]; tot = sum(it.values())
    return {"items": it, "total": tot, "per_product": tot / N, "remaining_of_100M": 1e8 - tot, "llm_only": sum(L), "unit": {**c, "strong doing 2a+2b directly": direct}}
def solve(f, hi=1.):                                                             # largest share that keeps the total within KRW 100M
    lo = 0.
    if f(hi) <= 1e8: return hi
    for _ in range(50): m = (lo + hi) / 2; lo, hi = (m, hi) if f(m) <= 1e8 else (lo, m)
    return lo
man = lambda v: round(v / 1e4)
if __name__ == "__main__":
    S = {k: run(k) for k in "ABCDE"}; b = S["D"]; u = b["unit"]; c1, c2a, c2b, c3, direct = u.values(); low = c2a + c2b
    sens = {}
    def sw(name, key, vals): sens[name] = {str(v): run(**({key: v} if not callable(key) else key(v)))["total"] for v in vals}
    sw("strong share", "s3", (.1, .2, .3, .4, .5)); sw("human review share", "review", (.001, .005, .01, .02)); sw("won per human judgment", "human", (300, 500, 1000))
    sw("image tokens x", lambda x: dict(rep_image=1120 * x, detail_image=560 * x, detail_image_hi=1120 * x), (.5, 1, 2)); sw("candidates K1 (K2 = 2 x K1)", lambda k: dict(k1=k, k2=2 * k), (20, 50, 100))
    sw("exchange rate", "fx", (1260, 1400, 1540)); sw("retry rate", "retry", (.0, .05, .15)); sw("share needing stage 2 (recovery)", "s2", (.1, .2, .3, .5)); sw("tokens per candidate", "per_cand", (25, 35, 60)); sw("strong model output tokens", "out3", (150, 500, 2000)); sw("detail images", "n_detail", (5, 10, 20))
    sens["strong model price"] = {"2026 price": run(strong="strong_2026")["total"], "2027 price": b["total"]}
    grid = {f"{h:g}": {f"{s:g}": run(s3=s, review=h)["total"] for s in (.05, .1, .2, .3, .4, .5)} for h in (.001, .005, .01, .02)}
    q = {"C_low (2a+2b)": low, "C_review (stage 3 re-decision)": c3, "C_direct (strong does 2a+2b)": direct, "assumed_q": A["s3"] / A["s2"], "D_per_uncertain_product": low + c3 * A["s3"] / A["s2"], "D_if_all_rereviewed": low + c3, "break_even_q": (direct - low) / c3}   # q > 1 means route D is cheaper than C at any q
    t = tokens(A); N = A["products"]; vol = {"stage 1 (lite)": N * t["1 lite: classify"][1], "stage 2 (lite)": N * A["s2"] * (t["2a lite: read details, propose branches"][1] + t["2b lite: re-select"][1]), "stage 3 (strong)": N * A["s3"] * t["3 strong: re-select"][1]}
    lite = vol["stage 1 (lite)"] + vol["stage 2 (lite)"]; fills = {"lite": lite * (1 + A["retry"]) / QUOTA["lite"], "strong": vol["stage 3 (strong)"] * (1 + A["retry"]) / QUOTA["strong"]}
    hours = {"24h": 24, "72h": 72, "7d": 168, "14d": 336}
    thr = {k: {"products_per_sec": N / h / 3600, "lite_tokens_per_sec": lite / h / 3600, "max_hours_per_lite_queue_fill": h / fills["lite"]} for k, h in hours.items()}
    prod_h = 7 * 8 * .7; staff = {str(s): {"hours_50k": 50_000 * s / 3600, "reviewers_7d": 50_000 * s / 3600 / prod_h, "hours_gold_43k": 43_000 * s / 3600, "won_per_productive_hour_at_500": 500 * 3600 / s, "won_per_paid_hour_at_70pct": 500 * 3600 / s * .7} for s in (15, 30, 60, 120)}
    R = lambda r, p, rec: r * p + (1 - r) * rec
    acc = {"assumed": "P(correct|present)=0.95", "missing_products_at_95": 250_000, "recall .95 no recovery": R(.95, .95, 0), "recall .95 recovery .5": R(.95, .95, .5), "recall .85 no recovery": R(.85, .95, 0), "recall .85 recovery .5": R(.85, .95, .5), "recall needed for 90% final, no recovery": .9 / .95, "recall needed for 90% final, recovery .5": (.9 - .5) / (.95 - .5)}
    mem = {"category_matrix_fp16_MB (10,000 x 768)": 1e4 * 768 * 2 / 1e6, "category_matrix_fp32_MB": 1e4 * 768 * 4 / 1e6, "product_vectors_fp16_GB (5M x 768)": 5e6 * 768 * 2 / 1e9, "product_vectors_fp32_GB": 5e6 * 768 * 4 / 1e9, "score_matrix_batch4096_fp16_MB": 4096 * 1e4 * 2 / 1e6, "score_matrix_batch4096_fp32_MB": 4096 * 1e4 * 4 / 1e6, "comparisons": 5e10}
    out = {"prices": PRICE, "assumptions": A, "tokens": t, "scenarios": S, "break_even": q, "sensitivity_D": sens, "grid_strong_x_review": grid,
           "limits": {"max_strong_share_D": solve(lambda x: run(s3=x)["total"]), "max_review_share_D": solve(lambda x: run(review=x)["total"], .1), "max_stage2_share_C": solve(lambda x: run("C", s2=x)["total"])},
           "volumes": vol, "queue_fills_tier3": fills, "throughput": thr, "staffing": staff, "human_judgments": {"gold": 43_000, "audit": A["audit"], "review": int(N * A["review"])}, "accuracy_illustration": acc, "memory": mem,
           "strong_on_everything_once": {"llm": (sa := N * won(A, "strong", t["1 lite: classify"][1], A["out3"])), "total": (b["total"] / (1 + A["contingency"]) - b["llm_only"] + sa) * (1 + A["contingency"])},
           "full_taxonomy_in_cached_prompt": {"tokens": 10_000 * A["per_cand"], "won_per_product_cached_0.0125": 10_000 * A["per_cand"] * .0125 / 1e6 * 1400}}
    json.dump(out, open(f"{H}/cost_model.json", "w"), indent=1, ensure_ascii=False)
    with open(f"{H}/cost_scenarios.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["item_won", *S]); [w.writerow([k, *[round(S[x]["items"][k]) for x in S]]) for k in b["items"]]; w.writerow(["total", *[round(S[x]["total"]) for x in S]])
    with open(f"{H}/cost_sensitivity.csv", "w", newline="") as f: w = csv.writer(f); w.writerow(["parameter", "value", "total_won", "change_from_base", "over_100M"]); [w.writerow([n, v, round(x), round(x - b["total"]), x > 1e8]) for n, d in sens.items() for v, x in d.items()]
    for k, s in S.items(): print(k, {i: man(v) for i, v in s["items"].items()}, "TOTAL", man(s["total"]), "LLM", man(s["llm_only"]))
    print({k: round(v, 2) for k, v in u.items()}); print(t); print({k: round(v, 3) for k, v in q.items()}); print({n: {v: man(x) for v, x in d.items()} for n, d in sens.items()}); print({h: {s: man(x) for s, x in d.items()} for h, d in grid.items()})
    for k in ("limits", "volumes", "queue_fills_tier3", "throughput", "staffing", "accuracy_illustration", "memory", "full_taxonomy_in_cached_prompt"): print(k, json.dumps(out[k]))
