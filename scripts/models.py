import io
import time

import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from data import ROOT, SEED, digest, dump, evaluate, project, read_rows, worlds

torch.set_num_threads(4)
torch.manual_seed(SEED)
EPOCHS = 24
BATCH = 128


def probe(name):
    if name == "linear":
        return nn.Linear(2560, 256)
    return nn.Sequential(nn.Linear(2560, 512), nn.GELU(), nn.Linear(512, 256))


class Space(nn.Module):
    def __init__(self, width, d, mode):
        super().__init__()
        self.mode = mode
        self.encoder = nn.Sequential(nn.Linear(width, 128), nn.GELU(), nn.Linear(128, d), nn.Sigmoid())
        self.decoder = nn.Sequential(nn.Linear(d, 128), nn.GELU(), nn.Linear(128, width))
        if mode == "learn":
            self.operator = nn.Sequential(nn.Linear(3*d, 128), nn.GELU(), nn.Linear(128, d), nn.Sigmoid())

    def combine(self, a, b):
        if self.mode != "learn":
            return torch.minimum(a, b)
        return self.operator(torch.cat([a+b, (a-b).abs(), a*b], -1))

    def fold(self, z, tree=False):
        if tree:
            while z.shape[1] > 1:
                z = self.combine(z[:, ::2], z[:, 1::2])
            return z[:, 0]
        state = z[:, 0]
        for item in z[:, 1:].unbind(1):
            state = self.combine(state, item)
        return state

    def forward(self, x):
        return self.decoder(self.fold(self.encoder(x)))

    def loss(self, x):
        z = self.encoder(x)
        reconstruction = F.binary_cross_entropy_with_logits(self.decoder(z), x)
        if self.mode == "ae":
            return reconstruction
        joint = x.amin(1)
        state = self.combine(z[:, 0], z[:, 1])
        composition = F.binary_cross_entropy_with_logits(self.decoder(state), joint)
        return reconstruction + composition + F.mse_loss(state, self.encoder(joint))


def inputs(rows, w):
    return torch.from_numpy(np.stack([[evaluate(f, w) for f in row["fs"]] for row in rows])).float()


def smoke(model, x, y=None):
    opt = torch.optim.AdamW(model.parameters(), lr=.003)
    loss = model.loss(x) if y is None else F.binary_cross_entropy_with_logits(model(x), y)
    loss.backward()
    grad = float(nn.utils.clip_grad_norm_(model.parameters(), 5))
    assert 0 < grad < float("inf")
    opt.step()
    buffer = io.BytesIO()
    torch.save(model.state_dict(), buffer)
    expected = model(x).detach()
    buffer.seek(0)
    with torch.no_grad():
        for p in model.parameters():
            p.zero_()
    model.load_state_dict(torch.load(buffer, weights_only=True))
    assert torch.equal(expected, model(x))
    return dict(loss=loss.item(), grad=grad, reload=True)


if __name__ == "__main__":
    start = time.perf_counter()
    out = ROOT / "cp0"
    x = torch.from_numpy(np.load("runs/cp0.npy"))
    assert digest(out / "formulas.gz") == __import__("json").loads((out / "encoder.json").read_text())["inputs"]
    w = worlds(8)
    rows = read_rows(out / "formulas.gz")[:len(x)]
    assert all(r["split"] == "train" for r in rows)
    y = torch.tensor(np.stack([evaluate(r["ast"], w) for r in rows])).float()
    report = {name: smoke(probe(name), x*50, y) for name in ["linear", "mlp"]}
    for n in [4, 8, 10, 12]:
        w = worlds(n)
        tasks = read_rows(out / f"tasks{n}.gz")[:32]
        masks = inputs(tasks, w)
        for mode in ["ae", "min", "learn"]:
            model = Space(2**n, 32, mode)
            result = smoke(model, masks)
            predicted = model(masks).detach().numpy() >= 0
            result["answers"] = [project(m, t["q"], w).tolist() for m, t in zip(predicted, tasks)]
            result["oracle"] = [project(m, t["q"], w).tolist() for m, t in zip(masks.bool().all(1).numpy(), tasks)]
            report[f"{n}-{mode}"] = result
    report["cpu_seconds"] = time.perf_counter()-start
    report["torch"] = torch.__version__
    dump(out / "smoke.json", report)
