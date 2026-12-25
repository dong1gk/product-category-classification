"""Encode products and category paths. usage: 02_embed.py DATA_DIR small|base"""
import sys, time, numpy as np, pandas as pd, torch
from sentence_transformers import SentenceTransformer
D, size = sys.argv[1:3]
dev = "mps" if torch.backends.mps.is_available() else "cpu"
m = SentenceTransformer(f"intfloat/multilingual-e5-{size}", device=dev)
m.max_seq_length = 64 if size == "small" else 160
if dev == "mps": m.half()
tr, te = (pd.read_parquet(f"{D}/{s}.parquet") for s in ("train", "test"))
def text(d):
    if size == "small": return ("query: " + d.product_title).tolist()          # cheap tier: title only
    return ("query: " + d.product_title + ". " + d.product_description.str[:800]).tolist()  # rich tier
cats = sorted(set(tr.ground_truth_category) | set(te.ground_truth_category))
enc = lambda x: m.encode(x, batch_size=128, normalize_embeddings=True, show_progress_bar=False).astype("float32")
out = {"cats": enc(["passage: " + c for c in cats])}
for n, d in (("test", te), ("train", tr)):
    t = time.time(); out[n] = enc(text(d)); print(size, n, len(d), f"{len(d)/(time.time()-t):.0f}/s", flush=True)
np.savez(f"{D}/emb_{size}.npz", **out)
