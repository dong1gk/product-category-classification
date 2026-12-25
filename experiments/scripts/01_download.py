"""Download only the text columns of Shopify/product-catalogue (images are skipped)."""
import sys, pyarrow.parquet as pq, pandas as pd
from huggingface_hub import HfFileSystem
OUT = sys.argv[1]
REV = "002ca15536bb015ebc47b99cc2d716d7040bb09e"
COLS = ["product_title", "product_description", "potential_product_categories", "ground_truth_category"]
fs = HfFileSystem()
for split, n in [("train", 15), ("test", 5)]:
    parts = []
    for i in range(n):
        p = f"datasets/Shopify/product-catalogue@{REV}/data/{split}-{i:05d}-of-{n:05d}.parquet"
        with fs.open(p, block_size=2**20) as f:
            parts.append(pq.read_table(f, columns=COLS).to_pandas())
        print(split, i, len(parts[-1]), flush=True)
    pd.concat(parts, ignore_index=True).to_parquet(f"{OUT}/{split}.parquet")
