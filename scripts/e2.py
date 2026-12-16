"""CPU training, independent by world size. Evaluation loads the selected checkpoints."""
import argparse
import json
import time
from pathlib import Path

import torch
from torch.nn import functional as F

from data import ROOT, SEED, digest, dump, read_rows, worlds
from metrics import calibrate
from models import BATCH, EPOCHS, Space, inputs

OUT = ROOT / "e2"
CACHE = Path("runs/i1")
CACHE.mkdir(parents=True, exist_ok=True)


def settings(n):
    yield "ae", 32
    yield "min", 32
    yield "learn", 32
    if n == 8:
        yield "learn", 16
        yield "learn", 64


def train(n):
    w = worlds(n)
    data = read_rows(ROOT / f"cp0/tasks{n}.gz")
    x, val = [inputs([row for row in data if row["split"] == split], w) for split in ("train", "val")]
    batch = 32 if n == 12 else BATCH
    for mode, d in settings(n):
        name = f"{n}-{mode}-{d}"
        path = CACHE / (name+".pt")
        record = OUT / (name+".json")
        if record.exists():
            assert digest(path) == json.loads(record.read_text())["sha256"]
            continue
        start = time.perf_counter()
        torch.manual_seed(SEED)
        model = Space(2**n, d, mode)
        optimizer = torch.optim.AdamW(model.parameters(), lr=.003)
        rng = torch.Generator().manual_seed(SEED)
        epoch_loss = []
        for epoch in range(EPOCHS):
            total = 0
            for idx in torch.randperm(len(x), generator=rng).split(batch):
                optimizer.zero_grad()
                loss = model.loss(x[idx])
                loss.backward()
                torch.nn.utils.clip_grad_norm_(model.parameters(), 5, error_if_nonfinite=True)
                optimizer.step()
                total += loss.item()*len(idx)
            epoch_loss.append(total/len(x))
        with torch.inference_mode():
            probs = torch.cat([model(v).sigmoid() for v in val.split(batch)]).numpy()
            threshold = calibrate(val.bool().all(1).numpy(), probs)
        torch.save(model.state_dict(), path)
        dump(record, dict(n=n, mode=mode, d=d, batch=batch, losses=epoch_loss,
                          threshold=threshold, sha256=digest(path), seconds=time.perf_counter()-start,
                          parameters=sum(p.numel() for p in model.parameters())))
        print(name, epoch_loss[-1], threshold, flush=True)


def load(n, mode, d):
    name = f"{n}-{mode}-{d}"
    record = json.loads((OUT / (name+".json")).read_text())
    path = CACHE / (name+".pt")
    assert digest(path) == record["sha256"]
    model = Space(2**n, d, mode)
    model.load_state_dict(torch.load(path, weights_only=True))
    return model.eval(), record["threshold"]


if __name__ == "__main__":
    for size in (8, 4, 10, 12):
        train(size)
