"""Build the Markdown copy and the wiki pages from submission/product_classification_ko.docx, the single source for the text.
usage: python tools/build_docs.py WIKI_DIR   (needs python-docx)"""
import docx,re,sys,os,unicodedata
from docx.table import Table
from docx.text.paragraph import Paragraph
from docx.text.hyperlink import Hyperlink
W,R=sys.argv[1],os.path.join(os.path.dirname(os.path.abspath(__file__)),".."); os.makedirs(f"{W}/images",exist_ok=True); d=docx.Document(f"{R}/submission/product_classification_ko.docx"); nfc=lambda s:unicodedata.normalize("NFC",s)
FIG=["fig1_cascade","fig2_conditional_recall","fig3_information_vs_size","fig4_architecture","fig5_cost","fig6_roadmap","fig7_future_classifier","figA1_fixed_vs_introduced","figA2_recovery_proxy","figA3_budget_heatmap"]
MONO=("Menlo","Courier","Consolas","Monaco","D2Coding")
def ismono(r):
    f=r._r.find('.//{*}rFonts'); return f is not None and any(any(m in v for m in MONO) for v in f.attrib.values())
esc=lambda t:re.sub(r'([*_~<>])',r'\\\1',t)
def inline(p,table=False):
    out=[]
    for it in p.iter_inner_content():
        rs=it.runs if isinstance(it,Hyperlink) else [it]; seg=[]
        for r in rs:
            if r.text: seg.append(("code" if ismono(r) else "bold" if r.bold else "", r.text))
        if isinstance(it,Hyperlink): out.append(("link",f"[{''.join(t for _,t in seg)}]({it.address})"))
        else: out+=seg
    m=[]
    for k,t in out:
        if m and m[-1][0]==k and k!="link": m[-1][1]+=t
        else: m.append([k,t])
    s=""
    for k,t in m:
        if k=="code": s+=f"`{t}`"
        elif k=="bold":
            c=t.strip(); s+=t[:len(t)-len(t.lstrip())]+(f"<b>{esc(c)}</b>" if c else "")+t[len(t.rstrip()):] if c else t
        elif k=="link": s+=t
        else: s+=esc(t)
    s=s.replace("\n","<br>" if table else "  \n"); return s.replace("|","\\|") if table else s
blocks=[]; nimg=0; plain=[]
for e in d.element.body:
    if e.tag.endswith('}p'):
        p=Paragraph(e,d); t=p.text; st=p.style.name; emb=e.findall('.//{*}blip')
        for b in emb:
            rid=[v for k,v in b.attrib.items() if k.endswith('embed')][0]; n=FIG[nimg]; nimg+=1
            data=d.part.related_parts[rid].blob
            for o in (f"{R}/submission/figures/{n}.png",f"{W}/images/{n}.png"): open(o,"wb").write(data)
            blocks.append(["img",n,""])
        if not t.strip(): continue
        plain.append(t)
        if st.startswith("Heading"): blocks.append(["h",int(st[-1]),nfc(t.strip())])
        elif st=="List Bullet": blocks.append(["ul",inline(p)])
        elif st=="List Number": blocks.append(["ol",inline(p)])
        elif t.startswith("s_text(") or all(ismono(r) for r in p.runs if r.text.strip()) : blocks.append(["code",t])
        elif re.match(r"(그림|표) A?\d+\. ",t): blocks.append(["cap",inline(p)]); 
        else: blocks.append(["p",inline(p)])
        if blocks[-1][0]=="cap" and len(blocks)>1 and blocks[-2][0]=="img": blocks[-2][2]=t
    elif e.tag.endswith('}tbl'):
        T=Table(e,d); rows=[]
        for r in T.rows: rows.append([" ".join(inline(q,True) for q in c.paragraphs) for c in r.cells]); plain+=[c.text for c in r.cells]
        blocks.append(["table",rows])
assert nimg==10
def md(bs,base,img="images"):
    o=[]; prev=None; n=0
    for b in bs:
        k=b[0]
        if k=="ol": n=n+1 if prev=="ol" else 1; s=f"{n}. {b[1]}"
        elif k=="ul": s="- "+b[1]
        elif k=="h": s="#"*max(2,b[1]-base+1)+" "+b[2]
        elif k=="img": s=f"![{b[2]}]({img}/{b[1]}.png)"
        elif k=="cap": s=f"<sub>{b[1]}</sub>"
        elif k=="code": s="```text\n"+b[1]+"\n```"
        elif k=="table":
            r=b[1]; s="\n".join(["| "+" | ".join(r[0])+" |","|"+"---|"*len(r[0])]+["| "+" | ".join(x)+" |" for x in r[1:]])
        else: s=b[1]
        if o: o.append("\n" if k in("ol","ul") and prev==k else "\n\n")
        o.append(s); prev=k
    return "".join(o)
# cut into sections at chosen headings
starts={"요약":"요약","1. 문제":"1.-문제-정의와-설계-조건","2. 초기":"2.-초기-가설과-실험","3. 아키":"3.-대안-비교와-선정","4. 최종":"4.-시스템-아키텍처","5. 데이":"5.-정답셋과-파일럿","6. 비용":"6.-비용과-처리-성능","7. 운영":"7.-운영-안정성","8. 단계":"8.-단계별-로드맵","9. 전용":"9.-전용-분류-모델","10. 배":"10.-배포와-지속-개선","참고 자":"참고-자료","AI 활용 내역":"AI-활용-내역","A. ":"부록-A.-데이터와-평가","B. ":"부록-B.-조건별-정확도","C. ":"부록-C.-단계-구조-분석","D. ":"부록-D.-확신도-신호","E. ":"부록-E.-후보-복구","F. ":"부록-F.-비용-계산","G. ":"부록-G.-임베딩-계산-규모","H. ":"부록-H.-전용-모델의-경제성"}
starts={nfc(k):nfc(v) for k,v in starts.items()}; pages={}; cur=None; extra=[]
for b in blocks:
    if b[0]=="h" and b[1]<=2:
        k=next((v for s,v in starts.items() if b[2].startswith(s)),None)
        if k: cur=k; pages[k]=[]; base=b[1]; continue
        if b[1]==1: cur="_"+b[2]; pages[cur]=[]; continue
    (pages[cur] if cur else extra).append(b)
print("unplaced:",[x[1:3] for x in extra]); print({k:len(v) for k,v in pages.items()})
main=[starts[nfc(k)] for k in ("1. 문제","2. 초기","3. 아키","4. 최종","5. 데이","6. 비용","7. 운영")]; road=[starts[nfc(k)] for k in ("8. 단계","9. 전용","10. 배")]; app=[v for v in pages if v.startswith(nfc("부록"))]
name=lambda s:s.replace("-"," "); link=lambda s:f"[[{name(s)}|{s}]]"
seq=main+road
for k,b in pages.items():
    if k.startswith("_") or k==nfc("요약"): continue
    t=md(b,2)
    if k==nfc("부록-A.-데이터와-평가") and (nfc("_기술 부록") in pages): t=md(pages[nfc("_기술 부록")],2)+"\n\n"+t
    if k in seq:
        i=seq.index(k); t+="\n\n---\n"+" · ".join(([f"이전: {link(seq[i-1])}"] if i else [])+([f"다음: {link(seq[i+1])}"] if i+1<len(seq) else [f"다음: {link(nfc('AI-활용-내역'))}"]))
    open(f"{W}/{k}.md","w").write(t+"\n")
ex=[nfc("설계-변경-과정"),nfc("실험-재현-방법"),nfc("참고-자료"),nfc("AI-활용-내역")]
L=lambda xs:"\n".join("- "+link(x) for x in xs)
REPO="https://github.com/dong1gk/product-category-classification"
open(f"{W}/Home.md","w").write(f"""# 대규모 상품 카테고리 자동 분류 시스템 설계

{md(pages[nfc('요약')],2)}

![전수 처리 흐름과 단계별 확정 조건](images/fig4_architecture.png)

## 1-1. 모델 아키텍처 설계
{L(main)}

## 1-2. 고도화 로드맵
{L(road)}

## 배경과 참고 자료
{L(ex)}

## 기술 부록
{L(app)}

---
전체 문서: [PDF]({REPO}/blob/main/submission/product_classification_ko.pdf) · [Word]({REPO}/blob/main/submission/product_classification_ko.docx) · [코드]({REPO})
""")
open(f"{W}/_Sidebar.md","w").write(f"[[처음으로|Home]]\n\n**1-1. 아키텍처**\n{L(main)}\n\n**1-2. 로드맵**\n{L(road)}\n\n**배경**\n{L(ex)}\n\n**기술 부록**\n{L(app)}\n\n[코드 저장소]({REPO})\n")
open(f"{W}/_Footer.md","w").write("실험은 공개 데이터의 텍스트로 수행했습니다. LLM, 이미지, 한국어 상품의 성능은 측정하지 않았습니다.\n")
open(f"{W}/{ex[0]}.md","w").write(nfc(f"""처음 설계는 작은 분류 모델이 쉬운 상품을 처리하고 어려운 상품만 LLM에 보내는 구조였습니다. 실험과 비용 계산을 거치며 다음과 같이 바뀌었습니다.

| 확인한 내용 | 이전 설계 | 최종 설계 |
|---|---|---|
| 1차 LLM의 전수 처리 비용은 약 447만 원 | 전용 분류 모델을 먼저 개발 | 저비용 LLM이 먼저 처리하고, 전용 모델은 라벨이 쌓인 뒤 개발 |
| 확신도 하위 20% 상품은 후보 20개에 정답이 있는 비율이 25.5% | 첫 후보를 그대로 LLM에 전달 | 후보를 다시 만드는 단계를 추가 |
| 같은 정보로 다시 검색하면 누락된 정답의 28.1%만 복구 | 상위 분류 하나를 골라 그 안에서 재검색 | 상세페이지 정보를 먼저 얻고 중분류를 최대 5개 탐색 |
| 상위 LLM이 두 작업을 모두 하면 건당 25.73원 | 불확실한 상품을 상위 LLM에 바로 전달 | 저비용 LLM이 먼저 다시 분류 (기본 가정에서 건당 약 8.65원) |

## 수정한 오류
- **후보 재현율.** 초안은 앙상블의 전체 상품 기준 값인 77%를 인용했습니다. 실제로 필요한 값은 추가 처리가 필요한 상품에서 1차 모델이 만든 후보의 재현율이었습니다.
- **인코더 선택 근거.** 라벨을 사용한 실험을 라벨 없는 상황의 근거로 썼습니다. 라벨 없는 비교를 새로 실행해 바꿨습니다.
- **비용 비교.** 상위 LLM의 재검토 비용 14.33원을 전체 작업을 직접 처리하는 비용으로 잘못 사용했습니다. 25.73원으로 바로잡았습니다.


## 로드맵 보완
- **라벨의 출처 구분.** 사람 확정, 자동 확정, 불일치, 잠정 분류를 나누고 학습에 쓸 조건을 정했습니다. 모델이 서로 같은 답을 냈다는 이유만으로 정답으로 쓰지 않습니다.
- **전용 모델의 도입 조건.** 가정한 비용에서는 신규·변경 상품이 월 약 86만 건 이상이어야 12개월 안에 투자비와 검증비를 회수합니다.
- **배포 판정 비용.** 두 방식의 답이 다른 상품만 라벨링해, 10%가 다르다고 가정할 때 비용을 약 3,375만 원에서 338만 원으로 줄였습니다.

자세한 근거는 {link(main[1])}, {link(main[2])}, {link(road[1])}, {link(road[2])}, {link(ex[3])}에 있습니다.
"""))
t=open(f"{R}/experiments/README.md").read().split("\n",2)[2].replace("](results","]("+REPO+"/blob/main/experiments/results"); open(f"{W}/{ex[1]}.md","w").write(f"코드와 결과 파일은 [experiments/]({REPO}/tree/main/experiments)에 있습니다.\n\n"+t)
open(f"{R}/submission/product_classification_ko.md","w").write("<!-- product_classification_ko.docx에서 생성한 파일입니다. Word 파일을 고친 뒤 tools/build_docs.py를 실행하세요. -->\n\n"+md([["h",b[1],b[2]] if b[0]=="h" else b for b in blocks],2,"figures")+"\n")
# ---- checks: every paragraph and cell survives, links resolve
allmd="".join(open(f"{W}/{f}").read() for f in os.listdir(W) if f.endswith(".md"))
flat=lambda s:re.sub(r"[\s`*\\|]|</?b>|<br>|</?sub>","",re.sub(r"\]\(http[^)]*\)|\[(?!\[)","",nfc(s)))
A=flat(allmd); skip={b[2] for b in blocks if b[0]=="h"}; miss=[t for t in plain if t.strip() and nfc(t.strip()) not in skip and flat(t).replace("]","") not in A.replace("]","")]
print("missing text:",miss)
for m in re.findall(r"\[\[[^|\]]+\|([^\]]+)\]\]",allmd): assert os.path.exists(f"{W}/{m}.md"),m
for m in re.findall(r"\]\((images/[^)]+)\)",allmd): assert os.path.exists(f"{W}/{m}"),m
print("links ok",len(os.listdir(W)))
