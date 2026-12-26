"""Check that the numbers quoted in the Word source match the cost model, and that Markdown, PDF and wiki carry the same roadmap.
usage: python tools/check_docs.py WIKI_DIR   (needs python-docx and pymupdf)"""
import sys, os, re, json, subprocess, unicodedata, docx, pymupdf
R = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".."); W = sys.argv[1]
for s in ("cost_model", "roadmap_economics"): subprocess.run([sys.executable, f"{R}/analysis/{s}.py"], check=True, stdout=subprocess.DEVNULL)
C, E = (json.load(open(f"{R}/analysis/{n}.json")) for n in ("cost_model", "roadmap_economics"))
squash = lambda s: re.sub(r"\s+|\*\*|</?b>|\\\\", "", unicodedata.normalize("NFC", s))
d = docx.Document(f"{R}/submission/product_classification_ko.docx"); rows = ["|".join(c.text for c in r.cells) for t in d.tables for r in t.rows]
T = squash("\n".join([p.text for p in d.paragraphs] + rows)); M = squash(open(f"{R}/submission/product_classification_ko.md").read())
P = squash("".join(p.get_text() for p in pymupdf.open(f"{R}/submission/product_classification_ko.pdf"))); K = squash("".join(open(f"{W}/{f}").read() for f in sorted(os.listdir(W)) if f.endswith(".md")))
man = lambda v: f"{v/1e4:,.1f}만 원"; man0 = lambda v: f"{v/1e4:,.0f}만 원"; mo = lambda v: f"{v:.1f}개월"; won = lambda v: f"{v:.2f}원"; pct = lambda v: f"{v*100:.1f}%"
u, V, Q, G, S = E["per_product"], E["volume"], E["review_1M"], E["gate"], E["direct_share"]; row = lambda *x: "|".join(x)
def big(n): n = round(n, -2); return f"{int(n//10000)}만 {int(n%10000):,}건"
want = {"D/E unit": row("합계", won(u["D"]), won(u["E"])), "saving": f"건당 {won(u['saving'])}을 아끼는", "approval": f"검증비 약 {man0(E['investment']['approval'])}",
        "500k": row("50만 건", man(V["500000"]["net_month"]), mo(V["500000"]["payback_upfront_only"]), mo(V["500000"]["payback_total"])), "1M": row("100만 건", man(V["1000000"]["net_month"]), mo(V["1000000"]["payback_upfront_only"]), mo(V["1000000"]["payback_total"])),
        "100k": row("10만 건", man(V["100000"]["net_month"]).replace("-", "−"), "불가", "불가"), "min volume": f"약 {E['min_volume_12m']['upfront_only']/1e4:.0f}만 건|약 {E['min_volume_12m']['total']/1e4:.0f}만 건",
        "review +0.2": f"회수하는 기간이 {mo(Q['0.002']['payback_total'])}", "review limit": f"{E['review_rise_that_removes_saving_1M']*100:.2f}%p 높으면", "coverage": f"약 {E['min_direct_share_12m_1M']*100:.0f}%보다 낮아도",
        "stage 3 audit": f"약 {E['audit']['expected_of_random_5000']['stage 3']:.0f}건뿐이라", "stage 3 bound": f"하한이 {pct(E['audit']['stage3_lower_if_99pct'])}", "wilson": f"하한은 {pct(E['wilson']['99/100'])}이고, 1,000건 중 990건이면 {pct(E['wilson']['990/1000'])}",
        "incident CI": f"약 {E['wilson']['30/200'][0]*100:.0f}~{E['wilson']['30/200'][1]*100:.0f}%", "expand": f"{E['rollout_1000']['min_correct_to_expand']}건 이상 정답", "rollback": f"{E['rollout_1000']['max_correct_that_forces_rollback']}건 이하 정답", "double labels": f"약 {man0(E['doubling_60k_human_labels'])}",
        "total": f"약 {man0(C['scenarios']['D']['total'])}", "C": "1억 732만 원"}
assert round(C["scenarios"]["C"]["total"] / 1e4) == 10732
for k, s in Q.items(): want["H review " + k] = row(f"{float(k)*100:.1f}%p".replace("0.0%p", "0%p"), man(s["net_month"]), mo(s["payback_upfront_only"]), mo(s["payback_total"]))
for k, s in S.items(): want["H share " + k] = row(f"{float(k)*100:.0f}%" + (" (기본)" if k == "0.8" else ""), won(s["E"]), won(s["saving"]), mo(s["payback_total_500k"]), mo(s["payback_total_1M"]))
for k, s in G.items(): want["H gate " + k] = row(f"{float(k)*100:.0f}%", big(s["products"]), man0(s["cost"]), man0(s["cost_if_all_labelled"]))
bad = [k for k, v in want.items() if squash(v) not in T]
for p in [p.text for p in d.paragraphs if len(p.text) > 25 and not p.style.name.startswith("Heading")] + [c.text for t in d.tables for r in t.rows for c in r.cells if len(c.text) > 12]:
    q = squash(p)
    if q not in P: bad.append("not in PDF: " + p[:50])
    if re.sub(r"\W", "", q) not in re.sub(r"\W", "", re.sub(r"\]\(http[^)]*\)|\[|`|<br>", "", M)): bad.append("not in Markdown: " + p[:50])
    if "하동완" not in p and re.sub(r"\W", "", q) not in re.sub(r"\W", "", re.sub(r"\]\(http[^)]*\)|\[|`|<br>", "", K)): bad.append("not in wiki: " + p[:50])
print(f"{len(want)} numbers checked"); print("PROBLEMS:", *bad, sep="\n") if bad else print("ALL OK"); sys.exit(bool(bad))
