"""Recompute answer counts from published records, without fitting any model."""
import json

import numpy as np

from data import ROOT, digest, dump, read_rows
from metrics import answers, masks


def indicator(indices, size):
    out = np.zeros(size, bool)
    out[indices] = True
    return out


def unpack(row, field):
    return np.unpackbits(np.frombuffer(bytes.fromhex(row[field]), np.uint8)).astype(bool)


e1 = ROOT / "e1"
e2 = ROOT / "e2"
formulas = read_rows(ROOT / "cp0/formulas.gz")
preds = read_rows(e1 / "predictions.gz")
assert [r["id"] for r in preds] == [i for i,row in enumerate(formulas) if row["split"]=="test"]
truth = np.stack([unpack(formulas[r["id"]], "mask") for r in preds])
report = json.loads((e1 / "metrics.json").read_text())
questions = read_rows(e1 / "questions.gz")
for name in ("ones", "frequency", "linear", "mlp", "oracle"):
    assert masks(truth,np.stack([unpack(r,name) for r in preds])) == report[name]["masks"]["all"]
    measured = answers([(np.array(q["oracle"]),np.array(q[name])) for q in questions])
    assert measured == report[name]["answers"]["all"]

summary = json.loads((e2 / "summary.json").read_text())
coverage = {}
for n in [4,8,10,12]:
    tasks = read_rows(ROOT / f"cp0/tasks{n}.gz")
    ids = {i for i,r in enumerate(tasks) if r["split"]=="test"}
    for path in e2.glob(f"{n}-*-traces.gz"):
        records = read_rows(path)
        assert len(records)==len(ids) and {r["id"] for r in records} == ids
        items = []
        for r in records:
            task = tasks[r["id"]]
            assert len(r["pred"])==len(r["true"])==len(task["fs"])
            assert r["q"]==task["q"]
            assert all(set(b)<=set(a) for a,b in zip(r["true"],r["true"][1:]))
            items.append(tuple(indicator(r[k][-1],2**len(r["q"])) for k in ("true","pred")))
        key = path.name.removesuffix("-traces.gz")
        assert answers(items)==summary[key]
        coverage[key] = len(items)
assert len(coverage)==18
dump(ROOT / "verification.json",dict(e1=len(preds), questions=len(questions), e2=coverage,
     hashes={str(f.relative_to(ROOT)):digest(f) for f in sorted(ROOT.glob("*/*")) if f.is_file()}))
print(len(preds), len(questions), sum(coverage.values()))
