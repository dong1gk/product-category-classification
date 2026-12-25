"""Fine-tune the encoder to pull products toward their category path, then re-encode.
usage: 02b_finetune.py DATA_DIR small|base   (settings fixed before seeing results; val/cal/test never trained on)"""
import sys, time, numpy as np, pandas as pd, torch, torch.nn.functional as F
from sentence_transformers import SentenceTransformer
D, size = sys.argv[1:3]; torch.manual_seed(0)
EP, LR, BS, ML = {"small": (4, 5e-5, 128, 64), "base": (2, 3e-5, 48, 128)}[size]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = SentenceTransformer(f"intfloat/multilingual-e5-{size}", device=dev); m.max_seq_length = ML
if dev == "mps": torch.mps.set_per_process_memory_fraction(0.45)   # fail cleanly rather than swap
enc_ = m[0].auto_model                                             # freeze embeddings + lower half to save memory
for p_ in [*enc_.embeddings.parameters(), *enc_.encoder.layer[:(8 if size == "base" else 6)].parameters()]: p_.requires_grad = False
tr, te = (pd.read_parquet(f"{D}/{s}.parquet") for s in ("train", "test"))
def text(d):
    if size == "small": return ("query: " + d.product_title).tolist()
    return ("query: " + d.product_title + ". " + d.product_description.str[:800]).tolist()
cats = sorted(set(tr.ground_truth_category) | set(te.ground_truth_category))
fit = np.random.default_rng(0).permutation(len(tr))[6000:]        # same split as 03_experiment.py
q, lab = text(tr), tr.ground_truth_category.to_numpy(dtype=object)
def fwd(x):
    f = {k: v.to(dev) for k, v in m.tokenize(x).items() if torch.is_tensor(v)}; return F.normalize(m(f)["sentence_embedding"], dim=1)
opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=0.01); steps = EP * (len(fit) // BS)
sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 50, max(0.02, 1 - s / steps)))
m.train(); n = 0; t0 = time.time()
for ep in range(EP):
    o = np.random.default_rng(ep).permutation(fit)
    for i in range(0, len(o) - BS + 1, BS):
        b = o[i:i + BS]; l = lab[b]
        s = 20 * fwd([q[j] for j in b]) @ fwd(["passage: " + c for c in l]).T
        same = torch.tensor(l[:, None] == l[None, :], device=dev) & ~torch.eye(BS, dtype=torch.bool, device=dev)
        s = s.masked_fill(same, -1e4); y = torch.arange(BS, device=dev)   # ignore same-category pairs
        loss = (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2
        opt.zero_grad(); loss.backward(); opt.step(); sch.step(); n += 1
        if n % 25 == 0:
            mem = torch.mps.driver_allocated_memory() / 1e9 if dev == "mps" else 0
            print(size, f"{n}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s mem {mem:.1f}GB", flush=True)
            if dev == "mps": torch.mps.empty_cache()
m.eval()
if dev == "mps": torch.mps.empty_cache()
enc = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype("float32")
np.savez(f"{D}/emb_{size}_ft.npz", cats=enc(["passage: " + c for c in cats]), test=enc(text(te)), train=enc(q))
print(size, "done", f"{time.time()-t0:.0f}s", flush=True)
