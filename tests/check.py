"""Run with PYTHONPATH=scripts python3 tests/check.py."""
from itertools import combinations
from hashlib import sha256

import numpy as np

from data import ROOT, SPLITS, dump, evaluate, project, read_rows, worlds


def scalar(f, state):
    if isinstance(f, int):
        return bool(state & (1 << f))
    a = scalar(f[1], state)
    if f[0] == "!":
        return not a
    b = scalar(f[2], state)
    return {"&": a and b, "|": a or b, ">": not a or b, "=": a == b}[f[0]]


def rules():
    w = worlds(8)
    a, b, c = w.T[:3]
    implies = ~a | b
    assert np.array_equal(implies, ~a | (a & b))
    assert not np.array_equal(implies, ~b | a)
    assert np.array_equal(evaluate((">", ("!", 1), ("!", 0)), w), implies)
    assert np.array_equal(~(a | b), ~a & ~b)
    assert np.array_equal(evaluate(("=", 0, 1), w), implies & (~b | a))
    assert not ((a & ~a) & ~b).any()
    assert project(a & implies, [1], w).tolist() == [False, True]
    assert project(~b & implies, [0], w).tolist() == [True, False]
    assert project(a & implies & (~b | c), [2], w).tolist() == [False, True]
    assert project((a | b) & (~a | c), [1, 2], w).tolist() == [False, True, True, True]
    assert project(a | b, [1], w).all() and project(implies, [1], w).all()
    assert project((a | b) & implies, [1], w).tolist() == [False, True]
    assert not project(a & ~a, [1], w).any()


def overlap(rows, key):
    groups = [{key(r) for r in rows if r["split"] == s} for s in SPLITS]
    return [len(a & b) for a, b in combinations(groups, 2)]


rules()
out = ROOT / "cp0"
rows = read_rows(out / "formulas.gz")
for row in rows[::2]:
    assert row["mask"] == np.packbits([scalar(row["ast"], i) for i in range(256)]).tobytes().hex()
summary = {"formula_semantics": overlap(rows, lambda r: r["mask"])}
for n in (4, 8, 10, 12):
    tasks = read_rows(out / f"tasks{n}.gz")
    w = worlds(n)
    for task in tasks:
        masks = [evaluate(f, w) for f in task["fs"]]
        joint = np.logical_and.reduce(masks)
        assert sha256(np.packbits(joint).tobytes()).hexdigest() == task["joint"]
        assert task["empty"] == (not joint.any())
        task["premises"] = tuple(sorted(np.packbits(m).tobytes() for m in masks))
    summary[f"{n}-nonempty_joint"] = overlap([r for r in tasks if not r["empty"]], lambda r: r["joint"])
    summary[f"{n}-unordered_K"] = overlap(tasks, lambda r: r["premises"])
assert not any(map(any, summary.values()))
dump(out / "overlap.json", summary)
print(summary)
