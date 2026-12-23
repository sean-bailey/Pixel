"""Fetch held-out eval + SFT datasets to the NAS (one-off, recorded for reproducibility).

Adds to /mnt/nas18/model_build/datasets/:
  - c4/en-validation/    C4 `en` validation split (allenai/c4) as parquet —
                         cross-distribution held-out evaluation for the
                         scale-parity project (all current metrics are on
                         FineWeb-Edu val, same distribution as training).
  - tulu-3-sft-mixture/  allenai/tulu-3-sft-mixture (~939k examples) —
                         plan Tier 1, substituted by UltraChat in Stage 1;
                         fetched now for future SFT robustness.

Run on the DGX Spark (NAS mounted at /mnt/nas18):
    ~/pixel-venv/bin/python experiments/fetch_extra_datasets.py
"""
import os
import time

from datasets import Dataset, load_dataset
from huggingface_hub import snapshot_download

DATASETS = "/mnt/nas18/model_build/datasets"


def fetch_c4_validation():
    out = os.path.join(DATASETS, "c4", "en-validation")
    if os.path.exists(os.path.join(out, "data.parquet")):
        print(f"c4 validation already at {out}")
        return
    t0 = time.perf_counter()
    ds = load_dataset("allenai/c4", "en", split="validation", streaming=True)
    rows = [row for row in ds]
    Dataset.from_list(rows).to_parquet(os.path.join(out, "data.parquet"))
    print(f"c4 en validation: {len(rows)} rows in {time.perf_counter() - t0:.0f}s "
          f"-> {out}/data.parquet")


def fetch_tulu3():
    out = os.path.join(DATASETS, "tulu-3-sft-mixture")
    if os.path.exists(os.path.join(out, "README.md")):
        print(f"tulu-3 already at {out}")
        return
    t0 = time.perf_counter()
    snapshot_download("allenai/tulu-3-sft-mixture", repo_type="dataset",
                      local_dir=out)
    print(f"tulu-3-sft-mixture fetched in {time.perf_counter() - t0:.0f}s -> {out}")


if __name__ == "__main__":
    os.makedirs(os.path.join(DATASETS, "c4"), exist_ok=True)
    fetch_c4_validation()
    fetch_tulu3()
    print("DONE")