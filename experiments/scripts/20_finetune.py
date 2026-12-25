"""Extra runs for ablation/seeds. usage: 20_finetune.py small|base title|desc SEED [--no-train]
Same recipe per encoder size as v1 02b_finetune.py; saves embeddings and (if trained) weights."""
import sys, os, time, numpy as np, torch, torch.nn.functional as F
from sentence_transformers import SentenceTransformer
from common import tr, te, cats, fit, CACHE
size, mode, seed = sys.argv[1], sys.argv[2], int(sys.argv[3]); train = "--no-train" not in sys.argv
EP, LR, BS = {"small": (4, 5e-5, 128), "base": (2, 3e-5, 48)}[size]; ML = 64 if mode == "title" else 128
tag = f"{size}_{mode}" + (f"_ft_s{seed}" if train else "_raw"); out = f"{CACHE}/emb_{tag}.npz"
if os.path.exists(out): print(tag, "exists"); sys.exit()
dev = "mps" if torch.backends.mps.is_available() else "cpu"; torch.manual_seed(seed)
if dev == "mps": torch.mps.set_per_process_memory_fraction(0.45)
m = SentenceTransformer(f"intfloat/multilingual-e5-{size}", device=dev); m.max_seq_length = ML
def text(d):
    if mode == "title": return ("query: " + d.product_title).tolist()
    return ("query: " + d.product_title + ". " + d.product_description.str[:800]).tolist()
q, lab = text(tr), tr.ground_truth_category.to_numpy(dtype=object); t0 = time.time()
if train:
    enc_ = m[0].auto_model
    for p in [*enc_.embeddings.parameters(), *enc_.encoder.layer[:(8 if size == "base" else 6)].parameters()]: p.requires_grad = False
    if size == "small" and mode == "desc": enc_.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    def fwd(x): return F.normalize(m({k: v.to(dev) for k, v in m.tokenize(x).items() if torch.is_tensor(v)})["sentence_embedding"], dim=1)
    opt = torch.optim.AdamW([p for p in m.parameters() if p.requires_grad], lr=LR, weight_decay=0.01); steps = EP * (len(fit) // BS); n = 0
    sch = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min((s + 1) / 50, max(0.02, 1 - s / steps))); m.train()
    for ep in range(EP):
        o = np.random.default_rng(1000 * seed + ep).permutation(fit)
        for i in range(0, len(o) - BS + 1, BS):
            b = o[i:i + BS]; l = lab[b]; s = 20 * fwd([q[j] for j in b]) @ fwd(["passage: " + c for c in l]).T
            same = torch.tensor(l[:, None] == l[None, :], device=dev) & ~torch.eye(BS, dtype=torch.bool, device=dev)
            s = s.masked_fill(same, -1e4); y = torch.arange(BS, device=dev); loss = (F.cross_entropy(s, y) + F.cross_entropy(s.T, y)) / 2
            opt.zero_grad(); loss.backward(); opt.step(); sch.step(); n += 1
            if n % 50 == 0:
                print(tag, f"{n}/{steps} loss {loss.item():.3f} {time.time()-t0:.0f}s", flush=True)
                if dev == "mps": torch.mps.empty_cache()
    m.save(f"{CACHE}/model_{tag}")
m.eval()
if dev == "mps": torch.mps.empty_cache()
enc = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype("float32")
np.savez(out, cats=enc(["passage: " + c for c in cats]), test=enc(text(te)), train=enc(q)); print(tag, "done", f"{time.time()-t0:.0f}s", flush=True)
