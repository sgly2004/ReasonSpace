import time
from collections import defaultdict

import numpy as np
import torch

from data import ROOT, digest, dump, project, read_rows, worlds, write_rows
from e2 import CACHE, load
from metrics import answers, masks
from models import inputs


@torch.inference_mode()
def diagnose(mode):
    start = time.monotonic()
    name = f"8-{mode}-32"
    model, threshold = load(8,mode,32)
    previous = {r["id"]:r for r in read_rows(ROOT / f"e2/{name}-traces.gz")}
    groups = defaultdict(list)
    for i, r in enumerate(read_rows(ROOT / "cp0/tasks8.gz")):
        if r["split"] == "test":
            groups[len(r["fs"])].append((i,r))
    w = worlds(8)
    stats = defaultdict(list)
    rows = []
    for length, tasks in groups.items():
        for offset in range(0,len(tasks),32):
            batch = tasks[offset:offset+32]
            x = inputs([r for _,r in batch],w)
            exact = x.cummin(1).values
            z = model.encoder(x)
            for j in range(length):
                target = exact[:,j]
                rolling = z[:,j] if not j else model.combine(rolling,z[:,j])
                paths = dict(readout=model.encoder(target),roll=rolling)
                if j:
                    paths["teacher"] = model.combine(model.encoder(exact[:,j-1]),z[:,j])
                decoded = {k:(model.decoder(v).sigmoid()>=threshold).numpy() for k,v in paths.items()}
                for b,(idx,r) in enumerate(batch):
                    t = target[b].bool().numpy()
                    a = project(t,r["q"],w)
                    record = dict(id=idx,length=length,step=j+1,q=r["q"],gold=a.tolist(),
                                  gold_mask=np.packbits(t).tobytes().hex())
                    for key,preds in decoded.items():
                        p = preds[b]
                        y = project(p,r["q"],w)
                        if key=="roll":
                            assert np.flatnonzero(y).tolist()==previous[idx]["pred"][j]
                        record[key] = [np.packbits(p).tobytes().hex(),y.tolist()]
                        for group in [f"L{length}_t{j+1}",f"t{j+1}",f"L{length}_all"]:
                            stats[key+"_"+group].append((t,p,a,y))
                        if j:
                            stats[key+"_paired"].append((t,p,a,y))
                    rows.append(record)
    assert len(rows)==9000
    out = ROOT.parent / "issue2/e3"
    write_rows(out / f"{name}.gz",rows)
    metrics = {}
    for key,values in stats.items():
        t,p,a,y = zip(*values)
        metrics[key] = dict(mask=masks(np.stack(t),np.stack(p)),answer=answers(list(zip(a,y))))
    dump(out / f"{name}.json",dict(threshold=threshold,sha256=digest(CACHE/(name+".pt")),
                                  seconds=time.monotonic()-start,metrics=metrics))
    print(name,[(k,round(v["answer"]["exact"],4)) for k,v in metrics.items() if k.endswith("paired")])


if __name__=="__main__":
    for mode in ["min","learn"]:
        diagnose(mode)
