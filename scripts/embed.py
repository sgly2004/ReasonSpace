"""Run on the designated shared card with CUDA_VISIBLE_DEVICES set."""
import argparse
import hashlib
import os
import time
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from data import ROOT, SEED, digest, dump, read_rows

args = argparse.ArgumentParser()
args.add_argument("model", type=Path)
args.add_argument("--smoke", action="store_true")
args.add_argument("--e4", action="store_true")
cfg = args.parse_args()
torch.manual_seed(SEED)
start = time.monotonic()
source = ROOT / "cp0/formulas.gz"
if cfg.e4:
    import json
    previous = json.loads((ROOT / "e1/encoder.json").read_text())
    assert digest(Path("runs/e1.npy")) == previous["vectors_sha256"]
    assert digest(source) == previous["inputs"]
    source = ROOT.parent / "issue2/e4/texts.gz"
rows = read_rows(source)
if cfg.e4:
    assert rows[:10000] == read_rows(ROOT / "cp0/formulas.gz")
    rows = rows[10000:]
texts = [r["text"] for r in rows]
assert len(set(texts)) == len(texts)
prefix = "cp0" if cfg.smoke else "e1"
if cfg.e4:
    prefix = "e4"
end = 32 if cfg.smoke else len(texts)
tokenizer = AutoTokenizer.from_pretrained(cfg.model, local_files_only=True, padding_side="left")
ids = tokenizer(texts, truncation=False, return_attention_mask=False)["input_ids"]
maximum = max(map(len, ids))
assert maximum <= 256
fingerprint = {p.name: digest(p) for p in sorted(cfg.model.iterdir())
               if p.suffix in (".json", ".safetensors", ".txt") and p.is_file()}
identity = dict(model="Qwen3-Embedding-4B", files=fingerprint, inputs=digest(source),
                pool="last valid token, L2", precision="bf16->fp32", batch=4,
                max_tokens=maximum, seed=SEED, torch=torch.__version__)
if cfg.e4:
    for key in ["model","files","pool","precision","batch","torch"]:
        assert identity[key] == previous[key]
cache = Path("runs") / hashlib.sha256(str(identity).encode()).hexdigest()
cache.mkdir(exist_ok=True, parents=True)
gb = 10**9
initial = torch.cuda.mem_get_info()[0]
# CP0 measured 8.47 GB including CUDA context. Reserve 3 GB plus margin.
if initial < 13.5*gb:
    raise RuntimeError("insufficient free memory")
torch.cuda.set_per_process_memory_fraction(9.6*gb/torch.cuda.get_device_properties(0).total_memory)
model = AutoModel.from_pretrained(cfg.model, local_files_only=True, dtype=torch.bfloat16).eval()
model.requires_grad_(False).to("cuda")
arrays = []
hits = 0
minimum = initial
peak = 0
with torch.inference_mode():
    for i in range(0, end, 4):
        dest = cache / f"{i}.npy"
        if dest.exists():
            arr = np.load(dest)
            hits += len(arr)
        else:
            if torch.cuda.mem_get_info()[0] < 4*gb:
                raise RuntimeError("pause for shared memory reserve")
            batch = tokenizer(texts[i:i+4], padding=True, truncation=False, return_tensors="pt").to("cuda")
            out = model(**batch, use_cache=False).last_hidden_state[:, -1].float()
            arr = torch.nn.functional.normalize(out).cpu().numpy()
            tmp = dest.with_suffix(".tmp.npy")
            np.save(tmp, arr)
            os.replace(tmp, dest)
        assert arr.shape == (min(4,end-i), 2560) and np.isfinite(arr).all()
        arrays.append(arr)
        minimum = min(minimum, torch.cuda.mem_get_info()[0])
        if i % 100 == 0 or i+4 == end:
            import subprocess
            usage = subprocess.check_output(["nvidia-smi", "--query-compute-apps=pid,used_memory",
                                             "--format=csv,noheader,nounits"], text=True)
            own = [int(line.split(",")[1]) for line in usage.splitlines()
                   if line.split(",")[0].strip() == str(os.getpid())]
            peak = max(peak, max(own)*2**20)
            print(i+4, peak, minimum, flush=True)
            assert peak <= 12*gb and minimum >= 3*gb
vectors = Path("runs") / f"{prefix}.npy"
np.save(vectors, np.concatenate(arrays))
dump((ROOT.parent / "issue2" if cfg.e4 else ROOT) / prefix / "encoder.json", dict(**identity, cache_hits=hits, encoded=end-hits,
     dim=2560, initial_free=initial, min_free=minimum, sampled_process_peak=peak,
     peak_reserved=torch.cuda.max_memory_reserved(), seconds=time.monotonic()-start,
     vectors_sha256=digest(vectors)))
