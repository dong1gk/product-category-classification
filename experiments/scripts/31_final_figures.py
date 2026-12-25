"""Charts for the submission, drawn only from results/*.json and analysis/cost_model.json"""
import json, os, matplotlib; matplotlib.use("Agg"); import matplotlib.pyplot as plt
H = os.path.dirname(os.path.abspath(__file__)); J = lambda n: json.load(open(f"{H}/../results/{n}.json")); C = json.load(open(f"{H}/../../analysis/cost_model.json")); OUT = f"{H}/../figures"; os.makedirs(OUT, exist_ok=True)
plt.rcParams.update({"font.family": "Apple SD Gothic Neo", "axes.unicode_minus": False, "font.size": 11})
INK, SUB, GRID, NAVY, BLUE, PALE, ORANGE, GRAY = "#191919", "#5f6670", "#e7e9ec", "#1b3f7a", "#257de0", "#a9c9ee", "#f47230", "#b8bec6"
def frame(title, sub, size=(8.6, 4.6), **adj):
    f, ax = plt.subplots(figsize=size, dpi=200); f.subplots_adjust(**{**dict(top=.81, bottom=.13, left=.09, right=.96), **adj})
    f.text(.03, .935, title, color=INK, fontweight="bold", fontsize=13.5); f.text(.03, .88, sub, color=SUB, fontsize=9.3)
    for k, s in ax.spines.items(): s.set_visible(k == "bottom"); s.set_color("#c2c6cc")
    ax.tick_params(colors=SUB, length=0); ax.set_axisbelow(True); return f, ax
def save(f, n): f.savefig(f"{OUT}/{n}.png"); plt.close(f)
def T(ax, s, xy, off=(0, 0), ha="center", c=INK, **k): ax.annotate(s, xy, xytext=off, textcoords="offset points", ha=ha, color=c, **k)
def pct(ax, ticks): ax.set_yticks(ticks); ax.set_yticklabels([f"{t}%" for t in ticks]); ax.grid(axis="y", color=GRID, lw=.8)
# cascade
r = J("cascade_analysis")["rows"]; x = [q["share"] * 100 for q in r]; y = [q["cascade_acc"] * 100 for q in r]; z = [q["random_expected_acc"] * 100 for q in r]; assert round(r[10]["share_of_full_gain"] * 100) == 76
f, ax = frame("저확신도 상품 50%만 추가 처리해 전체 정확도 개선폭의 76% 확보", "Shopify 공개 데이터 9,658건 · 분류 후보 10,476개 · 텍스트 기반 축소 실험 · 세로축은 28%에서 시작")
ax.plot(x, y, color=NAVY, lw=2.2, label="확신도가 낮은 상품부터 앙상블 적용"); ax.plot(x, z, color=ORANGE, lw=2, label="무작위 선택 시 기대 정확도 (계산값)"); ax.plot([50, 50], [z[10], y[10]], color=SUB, lw=1.2)
for v, c in ((y[10], NAVY), (z[10], ORANGE)): ax.plot(50, v, "o", ms=8, color=c, mec="white", mew=2, zorder=5)
T(ax, f"{y[10]:.1f}%", (50, y[10]), (0, 10)); T(ax, f"{z[10]:.1f}%", (50, z[10]), (0, -19)); T(ax, f"+{y[10]-z[10]:.1f}%p", (50, (y[10] + z[10]) / 2), (7, -4), "left", fontweight="bold"); T(ax, f"1차 모델만 {y[0]:.1f}%", (0, y[0]), (8, -15), "left"); T(ax, f"전체 앙상블 {y[-1]:.1f}%", (100, y[-1]), (-2, 11), "right")
ax.set(xlim=(0, 100), ylim=(28, 39), xticks=range(0, 101, 20)); ax.set_xticklabels([f"{t}%" for t in range(0, 101, 20)]); pct(ax, range(28, 40, 2)); ax.set_xlabel("추가 추론을 적용한 상품 비율 (비용 비율이 아님)", color=SUB); ax.set_ylabel("Top-1 정확도", color=SUB); ax.legend(frameon=False, loc="lower right", labelcolor=SUB); save(f, "cascade")
# conditional recall
R = {q["group"]: q for q in J("conditional_recall")["rows"] if q["generator"] == "small" and q["selection"] == "test rank"}; K = [20, 50, 100]; G = [("all", "전체 상품", GRAY), ("lowest_50", "확신도 하위 50%", BLUE), ("lowest_20", "확신도 하위 20%", NAVY)]
f, ax = frame("추가 판단이 필요한 상품일수록 후보에 정답이 없었다", "상품명 기반 1차 모델의 후보 K개에 정답이 포함된 비율 · Shopify 공개 데이터 9,658건")
for j, (g, n, c) in enumerate(G):
    v = [R[g][f"recall@{k}"] * 100 for k in K]; p = [i + (j - 1) * .27 for i in range(3)]; ax.bar(p, v, .25, color=c, label=n)
    for a, b in zip(p, v): T(ax, f"{b:.1f}%", (a, b), (0, 4), fontsize=10, fontweight="bold" if g == "lowest_20" else "normal")
ax.set_xticks(range(3)); ax.set_xticklabels([f"후보 {k}개" for k in K], color=INK); ax.set_ylim(0, 100); pct(ax, range(0, 101, 20)); ax.legend(frameon=False, loc="upper left", ncol=3, labelcolor=SUB, bbox_to_anchor=(0, 1.03)); save(f, "conditional_recall")
# information vs size
Z = {(q["encoder"], q["input"], q["setting"]): q["top1"] * 100 for q in J("zero_shot")["rows"]}; f, axs = plt.subplots(1, 2, figsize=(8.6, 4.4), dpi=200, sharey=True); f.subplots_adjust(top=.7, bottom=.1, left=.08, right=.97, wspace=.08)
f.text(.03, .935, "상품 설명 추가의 효과가 인코더 확대보다 크거나 비슷했다", color=INK, fontweight="bold", fontsize=13.5); f.text(.03, .88, "Top-1 정확도 · Shopify 공개 데이터 9,658건", color=SUB, fontsize=9.3)
for ax, (st, n) in zip(axs, (("zero-shot, centered", "라벨 없음 (zero-shot, 카테고리 이름만)"), ("fine-tuned + prototypes", "라벨 사용 (추가 학습, 인코더별 학습 설정이 다름)"))):
    for j, (e, c, l) in enumerate((("small", PALE, "e5-small"), ("base", NAVY, "e5-base"))):
        v = [Z[e, i, st] for i in ("title", "title+desc")]; p = [i + (j - .5) * .34 for i in range(2)]; ax.bar(p, v, .32, color=c, label=l); [T(ax, f"{b:.1f}%", (a, b), (0, 4)) for a, b in zip(p, v)]
    ax.set_xticks([0, 1]); ax.set_xticklabels(["상품명", "상품명 + 설명"], color=INK); ax.set_title(n, fontsize=10.5, color=SUB, loc="left", pad=10); ax.set_ylim(0, 43); pct(ax, range(0, 41, 10)); ax.tick_params(length=0, axis="y", colors=SUB); ax.tick_params(length=0, axis="x"); ax.set_axisbelow(True); [s.set_visible(k == "bottom") for k, s in ax.spines.items()]
f.legend(*axs[0].get_legend_handles_labels(), frameon=False, loc="upper right", ncol=2, labelcolor=SUB, bbox_to_anchor=(.975, .875)); save(f, "information_vs_size")
# appendix: budget heatmap
g = C["grid_strong_x_review"]; hs, ss = list(g), list(next(iter(g.values()))); f, ax = frame("총비용은 상위 LLM 비율보다 사람 검수 비율에 민감하다", "총비용 (만 원) · 굵은 숫자는 1억 원 초과 · 다른 가정은 기본값 유지", (8.6, 4), bottom=.15, left=.12)
from matplotlib.colors import LinearSegmentedColormap; M = [[g[h][s] / 1e4 for s in ss] for h in hs]; ax.imshow(M, cmap=LinearSegmentedColormap.from_list("b", ["#f3f7fc", "#7fb0e8"]), aspect="auto", vmin=4500, vmax=14500)
for i, q in enumerate(M):
    for j, v in enumerate(q):
        ax.text(j, i, f"{v:,.0f}", ha="center", va="center", color=INK, fontweight="bold" if v > 1e4 else "normal")
        if v > 1e4:
            if j == 0 or q[j-1] <= 1e4: ax.plot([j-.5]*2, [i-.5, i+.5], color=ORANGE, lw=2.5)
            if i and M[i-1][j] <= 1e4: ax.plot([j-.5, j+.5], [i-.5]*2, color=ORANGE, lw=2.5)
ax.set_xticks(range(len(ss))); ax.set_xticklabels([f"{float(s)*100:g}%" for s in ss]); ax.set_yticks(range(len(hs))); ax.set_yticklabels([f"{float(h)*100:g}%" for h in hs]); ax.set_xlabel("상위 LLM으로 보내는 비율 (주황색 선: 예산 1억 원 경계)", color=SUB); ax.set_ylabel("사람 검수 비율", color=SUB); ax.spines["bottom"].set_visible(False); save(f, "budget_heatmap")
# appendix: fixed vs introduced
d = J("cascade_analysis")["deciles"]; X = range(1, 11); f, ax = frame("앙상블 적용의 효과는 확신도가 낮은 상품에 집중됐다", "1차 모델의 답을 앙상블의 답으로 바꿨을 때 고친 오류와 새로 생긴 오류 · 구간당 약 966건"); ax.bar([i - .19 for i in X], [v["fixed"] for v in d], .35, color=NAVY, label="고친 오류"); ax.bar([i + .19 for i in X], [v["introduced"] for v in d], .35, color=ORANGE, label="새로 생긴 오류")
for i, v in zip(X, d): T(ax, str(v["fixed"]), (i - .19, v["fixed"]), (0, 3), fontsize=9); T(ax, str(v["introduced"]), (i + .19, v["introduced"]), (0, 3), fontsize=9)
ax.set_xticks(list(X)); ax.set_xticklabels(["가장 낮음", *map(str, range(2, 10)), "가장 높음"]); ax.set_xlabel("1차 모델의 확신도 구간 (10등분)", color=SUB); ax.set_ylabel("상품 수", color=SUB); ax.grid(axis="y", color=GRID, lw=.8); ax.legend(frameon=False, loc="upper right", labelcolor=SUB); save(f, "fixed_vs_introduced")
