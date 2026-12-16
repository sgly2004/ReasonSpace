"""Seeded finite-world benchmark. World w assigns bit i to switch i."""
import gzip
import hashlib
import itertools
import json
import random
from collections import Counter
from functools import lru_cache
from pathlib import Path

import numpy as np

SEED = 20261216
ROOT = Path("artifacts/issue1")
SPLITS = ("train", "val", "test")


def dump(path, obj):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n")


def write_rows(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with gzip.GzipFile(path, "wb", mtime=0) as stream:
        for row in rows:
            stream.write((json.dumps(row, ensure_ascii=False) + "\n").encode())


def read_rows(path):
    with gzip.open(path, "rt") as stream:
        return [json.loads(line) for line in stream]


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def worlds(n):
    return ((np.arange(2**n)[:, None] >> np.arange(n)) & 1).astype(bool)


def evaluate(f, w):
    if isinstance(f, int):
        return w[:, f]
    op, a, *rest = f
    x = evaluate(a, w)
    if op == "!":
        return ~x
    y = evaluate(rest[0], w)
    return {"&": x & y, "|": x | y, ">": ~x | y, "=": x == y}[op]


def render(f, style):
    if isinstance(f, int):
        return ("开关%s接通", "开关%s处于通电状态", "%s号开关已接通")[style] % chr(65 + f)
    op, a, *rest = f
    x = "（" + render(a, style) + "）"
    if op == "!":
        return ["并非", "下述情况不成立：", "不满足"][style] + x
    y = "（" + render(rest[0], style) + "）"
    templates = {"&": ["{}且{}", "{}与{}同时成立", "{}并且{}"],
                 "|": ["{}或{}（含两者）", "{}和{}至少一个成立", "{}、{}中至少一项为真"],
                 ">": ["若{}则{}", "{}是{}的充分条件", "只要{}就{}"],
                 "=": ["{}当且仅当{}", "{}是{}的充要条件", "{}和{}真假相同"]}
    return templates[op][style].format(x, y)


def structure(f):
    return "x" if isinstance(f, int) else f[0] + "".join(map(structure, f[1:]))


def depth(f):
    return 0 if isinstance(f, int) else 1 + max(map(depth, f[1:]))


def neg(a):
    return ("!", a)


def formulas():
    rng = random.Random(SEED)
    w = worlds(8)
    pool = {}
    for a, b in itertools.permutations(range(8), 2):
        for f in (a, neg(a), ("|", a, neg(a)), ("&", a, neg(a)),
                  (">", neg(b), neg(a)), (">", neg(a), neg(b)),
                  ("|", neg(a), b), ("&", neg(a), neg(b)), ("|", neg(a), neg(b)),
                  *[(op, a, b) for op in "&|>="], neg(("&", a, b)), neg(("|", a, b))):
            pool[f] = "basic"
    while len(pool) < 5000:
        a, b, c, d = rng.sample(range(8), 4)
        op, mid, end = rng.choices("&|>=", k=3)
        left = (op, a, neg(b) if rng.randrange(2) else b)
        right = (end, c, d) if rng.randrange(2) else c
        f = (mid, left, right)
        if rng.randrange(3) == 0:
            f = neg(f)
        pool.setdefault(f, "compound")
    masks = {f: np.packbits(evaluate(f, w)).tobytes().hex() for f in pool}
    held = {masks[f] for f in pool if structure(f).startswith("!=>")}
    # Hold out all formulas over A-D for a multi-premise language evaluation.
    held.update(masks[f] for f in pool if not set(str(f)) & set("4567"))
    held.update([masks[("&", 0, neg(0))], masks[("|", 0, neg(0))]])
    split = {}
    for key in sorted(set(masks.values())):
        r = rng.random()
        split[key] = "test" if key in held or r < .12 else "val" if r < .24 else "train"
    rows = []
    for f, kind in pool.items():
        group = split[masks[f]]
        for style in (0, 2 if group == "test" else 1):
            rows.append(dict(ast=f, text=render(f, style), style=style, mask=masks[f],
                             split=group, structure=structure(f), depth=depth(f), kind=kind))
    assert len(set(row["text"] for row in rows)) == len(rows)
    seen = {r["structure"] for r in rows if r["split"] == "train"}
    for row in rows:
        row["ood"] = row["structure"] not in seen
    return sorted(rows, key=lambda r: SPLITS.index(r['split']))


def project(mask, q, w):
    codes = w[:, q].astype(int) @ (1 << np.arange(len(q)))
    return np.bincount(codes[mask], minlength=2**len(q)) > 0


def task(kind, length, n, rng):
    v = rng.sample(range(n), n)
    a, b, c, d = v[:4]
    q = [b]
    if kind == "chain":
        chain = v[:min(length, n)]
        fs = [a] + [(">", x, y) for x, y in zip(chain, chain[1:])]
        q = [chain[-1]]
    elif kind == "mp":
        fs = [a, (">", a, b)]
    elif kind == "mt":
        fs, q = [neg(b), (">", a, b)], [a]
    elif kind == "resolution":
        fs, q = [("|", a, b), ("|", neg(a), c)], [b, c]
    elif kind == "joint":
        fs = [("|", a, b), (">", a, b)]
    elif kind == "free":
        fs, q = [("|", a, c), (">", c, d)], [b]
    elif kind == "inconsistent":
        fs = [("&", a, b), ("|", neg(a), neg(b))]
    elif kind == "partial":
        fs, q = [(">", a, b), ("|", a, c)], [a, b, c]
    else:
        fs, q = [], v[:rng.randint(1, 3)]
    # Add distinct clauses, excluding the queried switch for free tasks.
    allowed = v if n == 4 or kind != "free" else [x for x in v if x not in q]
    while len(fs) < length:
        x, y, z = rng.sample(allowed, 3)
        clause = (rng.choice("|>"), rng.choice([x, neg(x)]), (rng.choice("|>"), y, z))
        if kind == "free" and n == 4 and not evaluate(clause, np.array([[True]*n, [i != b for i in range(n)]])).all():
            continue
        if clause not in fs:
            fs.append(clause)
    flip = [rng.randrange(2) for _ in v]

    def replace(f):
        if isinstance(f, int):
            return neg(f) if flip[f] else f
        return (f[0], *map(replace, f[1:]))

    fs = list(map(replace, fs))
    return fs, q, [d] if [d] != q else [a]


def tasks(n):
    rng = random.Random(SEED)
    w = worlds(n)

    @lru_cache(None)
    def signature(f):
        return np.packbits(evaluate(f, w)).tobytes()

    used = set()
    sizes = (10000, 1000, 1200) if n == 8 else (2000, 300, 400)
    kinds = ["mp", "mt", "joint", "resolution", "free", "partial", "inconsistent", "chain", "random"]
    for group, size in zip(SPLITS, sizes):
        for i in range(size):
            length = [2, 4, 8, 16][i % 4] if group == "test" else 2
            kind = kinds[i % len(kinds)] if group == "test" else "random"
            for attempt in range(20000):
                fs, q, other = task(kind, length, n, rng)
                if group != "test":
                    a, b, c, d = rng.sample(range(n), 4)
                    if i % 10 == 0:
                        x = rng.choice([a, neg(a)])
                        fs = [("&", x, (rng.choice("&|>="), b, c)), ("&", neg(x), (rng.choice("&|>="), c, d))]
                    else:
                        fs = [(rng.choice("&|>="), x, (rng.choice("&|>="), y, neg(z) if rng.randrange(2) else z))
                              for x, y, z in (rng.sample(range(n), 3) for _ in range(2))]
                if group == "test" and attempt >= 5:
                    allowed = [x for x in range(n) if kind != "free" or x not in q]
                    x, y = rng.sample(allowed, 2)
                    fs[0] = ("&", fs[0], (rng.choice("|>="), x, rng.choice([y, neg(y)])))
                parts = sorted(signature(f) for f in fs)
                key = tuple(parts)
                if key in used or len(set(parts)) != length:
                    continue
                joint = np.bitwise_and.reduce(np.frombuffer(b"".join(parts), np.uint8).reshape(length, -1))
                empty = not joint.any()
                if empty != (kind == "inconsistent" or (group != "test" and i % 10 == 0)):
                    continue
                bucket = hashlib.sha256(joint.tobytes()).digest()[0] % 10
                owner = "train" if bucket < 6 else "val" if bucket < 8 else "test"
                if not empty and owner != group:
                    continue
                used.add(key)
                yield dict(split=group, kind=kind, fs=fs, q=q, other=other,
                           joint=hashlib.sha256(joint.tobytes()).hexdigest(), empty=empty)
                break
            else:
                raise RuntimeError((n, group, i, kind, length))


if __name__ == "__main__":
    out = ROOT / "cp0"
    rows = formulas()
    write_rows(out / "formulas.gz", rows)
    manifest = {}
    for split in SPLITS:
        sub = [r for r in rows if r["split"] == split]
        manifest[split] = dict(texts=len(sub), formulas=len(sub)//2, semantics=len(set(r["mask"] for r in sub)),
                               ood=sum(r["ood"] for r in sub), depth=Counter(r["depth"] for r in sub))
    for n in [8, 4, 10, 12]:
        data = list(tasks(n))
        write_rows(out / f"tasks{n}.gz", data)
        manifest[n] = Counter((r["split"], r["kind"], len(r["fs"])) for r in data)
        manifest[n] = {str(k): v for k, v in manifest[n].items()}
    manifest["sha256"] = {p.name: digest(p) for p in out.glob("*.gz")}
    dump(out / "manifest.json", manifest)
