import itertools
import json
import random
import time
from collections import defaultdict

import numpy as np
import torch
from torch.nn import functional as F

from data import ROOT, SEED, digest, dump, project, read_rows, render, worlds, write_rows
from metrics import answers, calibrate, classification, masks
from models import BATCH, EPOCHS, probe


def relations(x, y):
    ab = ~(x & ~y).any(1)
    ba = ~(y & ~x).any(1)
    return dict(eq=ab & ba, strict_ab=ab & ~ba, strict_ba=ba & ~ab,
                neither=~ab & ~ba, incompatible=~(x & y).any(1))


def geometry(scores, target):
    pos = scores[target]
    neg = np.sort(scores[~target])
    auc = None
    if len(pos) and len(neg):
        auc = float((np.searchsorted(neg, pos, "left")+np.searchsorted(neg, pos, "right")).mean()/2/len(neg))
    return dict(n=len(scores), mean=float(scores.mean()), sd=float(scores.std()),
                quantiles=np.quantile(scores, [.05, .5, .95]).tolist(), eq_auc=auc)


def pairs(rows, lookup):
    rng = random.Random(SEED)
    ids = list(range(len(rows)))
    for i in ids[::2]:
        yield i, i+1, "rewrite"
    for _ in range(20000):
        a, b = rng.sample(ids, 2)
        yield a, b, "sample"
    for a, b in itertools.permutations(range(4), 2):
        na, nb = ("!", a), ("!", b)
        imp = (">", a, b)
        for label, left, right in [
                ("contra", imp, (">", nb, na)), ("converse", imp, (">", b, a)),
                ("inverse", imp, (">", na, nb)), ("negation", a, na),
                ("demorgan_and", ("!", ("&", a, b)), ("|", na, nb)),
                ("demorgan_or", ("!", ("|", a, b)), ("&", na, nb)),
                ("related", a, imp), ("forward", ("&", a, b), a),
                ("backward", a, ("&", a, b)), ("iff", ("=", a, b), imp)]:
            for style in [0, 2]:
                yield lookup[render(left, style)], lookup[render(right, style)], label


def questions(lookup):
    for a, b, c, d in itertools.permutations(range(4)):
        imp = (">", a, b)
        for kind, fs, q in [
                ("mp", [a, imp], [b]), ("mt", [("!", b), imp], [a]),
                ("chain", [a, imp, (">", b, c), (">", c, d)], [d]),
                ("joint", [("|", a, b), imp], [b]),
                ("resolution", [("|", a, b), ("|", ("!", a), c)], [b, c]),
                ("irrelevant", [a, imp, c], [b]), ("permuted", [imp, a], [b]),
                ("unknown", [a, imp], [d]), ("inconsistent", [a, ("!", a)], [b])]:
            for style in [0, 2]:
                yield kind, [lookup[render(f, style)] for f in fs], q


def fit(name):
    torch.manual_seed(SEED)
    net = probe(name)
    opt = torch.optim.AdamW(net.parameters(), lr=.003)
    losses = []
    start = time.perf_counter()
    for epoch in range(EPOCHS):
        total = 0
        for idx in torch.randperm(len(train)).split(BATCH):
            batch = train[idx]
            opt.zero_grad()
            loss = F.binary_cross_entropy_with_logits(net(x[batch]), y[batch])
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 5)
            opt.step()
            total += loss.item()*len(batch)
        losses.append(total/len(train))
    with torch.no_grad():
        threshold = calibrate(y[val].bool().numpy(), net(x[val]).sigmoid().numpy())
        pred = net(x[test]).sigmoid().numpy() >= threshold
    path = __import__("pathlib").Path("runs") / (name+".pt")
    torch.save(net.state_dict(), path)
    costs[name] = dict(threshold=threshold, losses=losses, seconds=time.perf_counter()-start, sha256=digest(path))
    return pred


out = ROOT / "e1"
source = ROOT / "cp0/formulas.gz"
encoder = json.loads((out / "encoder.json").read_text())
assert digest(source) == encoder["inputs"] and digest(__import__("pathlib").Path("runs/e1.npy")) == encoder["vectors_sha256"]
rows = read_rows(source)
x = torch.from_numpy(np.load("runs/e1.npy"))*50
y = torch.tensor(np.stack([np.unpackbits(np.frombuffer(bytes.fromhex(r["mask"]), np.uint8)) for r in rows])).float()
train, val, test = [torch.tensor([i for i,r in enumerate(rows) if r["split"] == s]) for s in ["train","val","test"]]
truth = y[test].bool().numpy()
sample = [rows[i] for i in test]
lookup = {r["text"]: i for i, r in enumerate(sample)}
costs = {}
predictions = dict(oracle=truth, ones=np.ones_like(truth), frequency=np.broadcast_to(y[train].mean(0).numpy() >= .5, truth.shape),
                   linear=fit("linear"), mlp=fit("mlp"))
dump(out / "training.json", costs)
write_rows(out / "predictions.gz", (dict(id=int(t), **{k:np.packbits(v[i]).tobytes().hex() for k,v in predictions.items()})
                                     for i,t in enumerate(test)))
groups = defaultdict(list)
for i, row in enumerate(sample):
    for key in ["all", row["kind"], str(row["ast"][0]) if isinstance(row["ast"],list) else "atom",
                "depth"+str(row["depth"]), "style"+str(row["style"]), "ood"+str(row["ood"]),
                "constant"+str(truth[i].sum()) if truth[i].sum() in (0,256) else "ordinary"]:
        groups[key].append(i)
pairs_data = list(pairs(sample, lookup))
a, b = np.array([p[:2] for p in pairs_data]).T
gold = relations(truth[a], truth[b])
regular = truth.any(1) & ~truth.all(1)
pair_groups = defaultdict(list)
for i, (u, v, tag) in enumerate(pairs_data):
    pair_groups[tag].append(i)
    pair_groups["core" if regular[u] and regular[v] else "constants"].append(i)
    if not truth[u].any():
        pair_groups["vacuous_A"].append(i)
    if not truth[v].any():
        pair_groups["vacuous_B"].append(i)
    if sample[u]["ood"] or sample[v]["ood"]:
        pair_groups["ood"].append(i)
    pair_groups["depth"+str(max(sample[u]["depth"],sample[v]["depth"]))].append(i)
    if regular[u] and regular[v]:
        pair_groups["equivalent" if gold["eq"][i] else "different"].append(i)
        pair_groups["conflict" if gold["incompatible"][i] else "compatible"].append(i)
vectors = x[test]/50
scores = torch.cat([(vectors[u]*vectors[v]).sum(1) for u,v in zip(np.array_split(a,50),np.array_split(b,50))]).numpy()
report = {"cosine":{k:geometry(scores[g],gold["eq"][g]) for k,g in pair_groups.items()}}
w = worlds(8)
cases = list(questions(lookup))
multi = [dict(kind=k, ids=[int(test[i]) for i in ids], q=q) for k,ids,q in cases]
errors = []
pair_results = {}
for name, pred in predictions.items():
    rx = relations(pred[a], pred[b])
    pair_results[name] = np.stack(list(rx.values()),1)
    result = dict(masks={k:masks(truth[g],pred[g]) for k,g in groups.items()},
                  relations={k:{r:classification(gold[r][g],rx[r][g]) for r in gold} for k,g in pair_groups.items()},
                  operators={})
    for op, func in [("and",np.logical_and), ("or",np.logical_or)]:
        result["operators"][op] = masks(func(truth[a],truth[b]),func(pred[a],pred[b]))
    result["operators"]["not"] = masks(~truth,~pred)
    answer_groups = defaultdict(list)
    for i,(kind,ids,q) in enumerate(cases):
        t = project(truth[ids].all(0),q,w)
        p = project(pred[ids].all(0),q,w)
        multi[i][name] = p.tolist()
        answer_groups[kind].append((t,p))
        answer_groups["all"].append((t,p))
    result["answers"] = {k:answers(v) for k,v in answer_groups.items()}
    if name in ("linear","mlp"):
        for r in gold:
            for value in (False,True):
                bad = np.flatnonzero((gold[r]!=rx[r]) & (rx[r]==value) & regular[a] & regular[b])
                for i in bad[:2]:
                    errors.append(dict(model=name, relation=r, predicted=value, pair=int(i),
                                       texts=[sample[a[i]]["text"],sample[b[i]]["text"]]))
        for kind in answer_groups:
            failures = [i for i,row in enumerate(multi) if row["kind"]==kind and row[name]!=row["oracle"]]
            if failures:
                errors.append(dict(model=name, case=failures[0], task=kind))
    report[name] = result
write_rows(out / "pairs.gz", (dict(a=int(test[u]), b=int(test[v]), tag=k, cosine=float(scores[i]),
           **{name:values[i].tolist() for name,values in pair_results.items()}) for i,(u,v,k) in enumerate(pairs_data)))
write_rows(out / "questions.gz", multi)
dump(out / "errors.json", errors)
dump(out / "metrics.json",report)
