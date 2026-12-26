"""Section 9-2, 10 and appendix H: cost of adding the dedicated classifier, and the samples needed to approve it.
Per-product LLM costs come from cost_model.py (unrounded). Everything in B is an illustrative assumption, not a measurement
and not company data. Usage: python analysis/roadmap_economics.py"""
import json, os
from math import ceil, sqrt
from cost_model import A, run

B = dict(classifier=.50, upfront=12_000_000, fixed_month=300_000, e_stage1=.20, e_stage2=.10, e_stage3=.03,   # shares of ALL incoming products
         margin=.005, disagree=.10, target=.98, rollout_audits=3, audit_n=1000, months=12)
c1, c2a, c2b, c3, _ = run()["unit"].values(); c2 = c2a + c2b
D = c1 + A["s2"] * c2 + A["s3"] * c3
FALLBACK = c1 + B["e_stage2"] / B["e_stage1"] * c2 + B["e_stage3"] / B["e_stage1"] * c3      # cost of one product handed back to route D
def E(direct=1 - B["e_stage1"]): return B["classifier"] + (1 - direct) * FALLBACK            # direct = share settled by the classifier
def month(n, extra_review=0., direct=1 - B["e_stage1"]): return n * (D - E(direct) - extra_review * A["human"]) - B["fixed_month"]
def payback(invest, net): return invest / net if net > 0 else None
def wilson(ok, n, z=1.96):
    p, d, h = ok / n, 1 + z * z / n, z * sqrt(ok / n * (1 - ok / n) / n + z * z / 4 / n / n); m = p + z * z / 2 / n; return (m - h) / d, (m + h) / d
LABEL = A["human"] * (A["passes"] + A["adjudicate"])                                         # two annotators + adjudication
def gate(dis):
    """Products needed for the lower 95% bound of accuracy(E)-accuracy(D) to clear -margin with 80% power when the true difference is 0.
    Worst case: exactly one route is right whenever the two answers differ. Equal answers cannot change the difference, so only differing ones need labels."""
    n = (1.96 + .8416) ** 2 * dis / B["margin"] ** 2; return {"products": n, "labels": n * dis, "cost": n * dis * LABEL, "cost_if_all_labelled": n * LABEL}
CHECK = gate(B["disagree"])["cost"] + B["rollout_audits"] * B["audit_n"] * A["human"]; TOTAL = B["upfront"] + CHECK

if __name__ == "__main__":
    s, vols = D - E(), (100_000, 500_000, 1_000_000); need = lambda inv: ceil((inv / B["months"] + B["fixed_month"]) / s)
    auto = {"stage 1": A["products"] * (1 - A["s2"]), "stage 2": A["products"] * (A["s2"] - A["s3"]), "stage 3": A["products"] * (A["s3"] - A["review"])}
    share = {k: A["audit"] * v / sum(auto.values()) for k, v in auto.items()}; n3 = round(share["stage 3"])
    out = {"assumptions": B, "per_product": {"D": D, "E": E(), "saving": s, "fallback": FALLBACK}, "investment": {"upfront": B["upfront"], "approval": CHECK, "total": TOTAL},
           "volume": {str(n): {"net_month": month(n), "payback_upfront_only": payback(B["upfront"], month(n)), "payback_total": payback(TOTAL, month(n))} for n in vols},
           "min_volume_12m": {"upfront_only": need(B["upfront"]), "total": need(TOTAL)},
           "review_1M": {f"{r:.3f}": {"net_month": month(1e6, r), "payback_upfront_only": payback(B["upfront"], month(1e6, r)), "payback_total": payback(TOTAL, month(1e6, r))} for r in (0, .001, .002, .003)},
           "review_rise_that_removes_saving_1M": month(1e6) / 1e6 / A["human"],
           "direct_share": {f"{d:.1f}": {"E": E(d), "saving": D - E(d), "payback_total_500k": payback(TOTAL, month(5e5, 0, d)), "payback_total_1M": payback(TOTAL, month(1e6, 0, d))} for d in (.9, .8, .7, .6)},
           "min_direct_share_12m_1M": 1 - (D - B["classifier"] - (TOTAL / B["months"] + B["fixed_month"]) / 1e6) / FALLBACK,
           "gate": {f"{d:.2f}": gate(d) for d in (.05, .10, .20)}, "saving_per_allowed_error_1M": month(1e6) / (1e6 * B["margin"]),
           "audit": {"auto_accepted_max": auto, "expected_of_random_5000": share, "stage3_lower_if_99pct": wilson(.99 * n3, n3)[0], "top_up_stage3": B["audit_n"] - n3, "top_up_cost": (B["audit_n"] - n3) * A["human"]},
           "wilson": {"99/100": wilson(99, 100)[0], "990/1000": wilson(990, 1000)[0], "30/200": wilson(30, 200)}, 
           "rollout_1000": {"min_correct_to_expand": next(k for k in range(900, 1001) if wilson(k, 1000)[0] >= B["target"]), "max_correct_that_forces_rollback": max(k for k in range(900, 1001) if wilson(k, 1000)[1] < B["target"])},
           "doubling_60k_human_labels": 60_000 * A["human"]}
    json.dump(out, open(os.path.join(os.path.dirname(os.path.abspath(__file__)), "roadmap_economics.json"), "w"), indent=1, ensure_ascii=False); print(json.dumps(out, indent=1, ensure_ascii=False))
