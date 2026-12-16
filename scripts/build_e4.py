"""Deterministic relation families and independent queries. IDs index texts.gz."""
import itertools
import json
import random
from collections import Counter
from pathlib import Path

import numpy as np

from data import ROOT, SEED, digest, dump, evaluate, neg, project, read_rows, render, structure, worlds, write_rows

OUT = Path("artifacts/issue2/e4")
w = worlds(8)
rng = random.Random(SEED)
old = read_rows(ROOT/"cp0/formulas.gz")
assert digest(ROOT/"cp0/formulas.gz")==json.loads((ROOT/"e1/encoder.json").read_text())["inputs"]
texts = old.copy()
ids = {r["text"]:i for i,r in enumerate(old)}
full = (1<<256)-1


def sig(f):
    return int.from_bytes(np.packbits(evaluate(f,w)).tobytes(),"big")


def add(f,style=0):
    text = render(f,style)
    if text not in ids:
        ids[text] = len(texts)
        texts.append(dict(ast=f,text=text,mask=f"{sig(f):064x}"))
    return ids[text]


def label(a,b):
    return [a==b, a & ~b == 0, b & ~a == 0, a & b == 0]


def family(a,b):
    return [a,b,("&",a,b),("|",a,b),neg(a),(">",a,b),(">",neg(b),neg(a)),
            (">",b,a),(">",neg(a),neg(b))]


def key(fs):
    return tuple(sorted(sig(f) for f in fs))


def build():
    splits = ["train","val","test"]
    pools = {s:[r["ast"] for r in old if r["style"]==0 and r["split"]==s and r["kind"]=="compound"
                and 64<=sig(r["ast"]).bit_count()<=192] for s in splits}
    existing = {int(r["mask"],16):r["ast"] for r in old if r["split"]=="train"}
    children = [(r["ast"][1:],r["ast"]) for r in old if r["style"]==0 and r["split"]=="train"
                and isinstance(r["ast"],list) and r["ast"][0] in "&|!"
                and all(sig(f) in existing for f in r["ast"][1:])]
    pairs,ops,queries = [],[],[]
    owners = {}
    seen = set()
    joint_seen = {}
    occupied = set()
    old_k = {key(r["fs"]) for r in read_rows(ROOT/"cp0/tasks8.gz") if r["split"]=="test"}
    anchors = [add(("|",0,neg(0))),add(("&",0,neg(0)))]

    def register(s,fs):
        signatures = {sig(f) for f in fs} - {0,full}
        if any(owners.get(m,s)!=s or (s!="train" and m in existing) for m in signatures):
            return False
        owners.update({m:s for m in signatures})
        return True

    def pair(s,u,v,kind):
        if (u,v) in seen:
            return
        seen.add((u,v))
        a,b = [int(texts[i]["mask"],16) for i in (u,v)]
        pairs.append(dict(split=s,ids=[u,v],kind=kind,y=label(a,b)))

    for s,count in zip(splits,[245,65,85]):
        count_done = 0
        for _ in range(50000):
            if count_done==count:
                break
            a,b = rng.sample(pools[s],2)
            if s!="train":
                a = neg(neg(a))
            fs = family(a,b)
            values = list(map(sig,fs))
            if len(set(values))!=7 or 0 in values or full in values or key([a,b]) in occupied:
                continue
            if not register(s,fs):
                continue
            occupied.add(key([a,b]))
            ix = list(map(add,fs))
            for i,j,kind in [(0,1,"base"),(5,6,"contra"),(5,7,"converse"),(5,8,"inverse"),
                             (0,4,"neg"),(2,0,"strict_ab"),(0,2,"strict_ba"),(0,3,"subset"),
                             (3,1,"superset"),(2,4,"conflict"),(0,5,"related")]:
                pair(s,ix[i],ix[j],kind)
            pair(s,ix[1],add(b,1 if s=="train" else 2),"rewrite")
            for op,j,k in [("&",2,3),("|",3,2),("!",4,5)]:
                ops.append(dict(split=s,op=op,ids=[ix[0],ix[1],ix[j],ix[k]]))
            count_done+=1
        assert count_done==count,(s,count_done)
        for u in anchors:
            for v in anchors:
                pairs.append(dict(split=s,ids=[u,v],kind="anchor",y=label(*[int(texts[i]["mask"],16) for i in [u,v]])))
    for args,f in children:
        if not register("train",[*args,f]) or sig(f) in (0,full):
            continue
        u,v = add(args[0]),add(args[-1])
        if sig(f) not in (sig(args[0]),sig(args[-1])):
            ops.append(dict(split="train",op=f[0],ids=[u,v,add(f),u]))
            occupied.add(key(args))
    for s in ["val","test"]:
        for length in [2,4,8]:
            for i in range(96):
                kind = ["joint","partial","empty","irrelevant"][i%4]
                for _ in range(5000):
                    a,b,c,d,e,h,g,j = rng.sample(range(8),8)
                    x = rng.choice([a,neg(a)])
                    y = rng.choice([b,neg(b)])
                    first = ("&",("|",x,y),(">",c,neg(d)))
                    fs = [first,(">",x,y)]
                    q = [b]
                    if kind=="partial":
                        q = [b,e]
                    if kind=="empty":
                        fs[1] = ("&",neg(x),neg(y))
                    if kind=="irrelevant":
                        q = [e]
                    while len(fs)<length:
                        u,v = rng.sample([c,d,h,g,j],2)
                        clause = (rng.choice(["|",">"]),u,v)
                        if clause not in fs:
                            fs.append(clause)
                    k = key(fs)
                    joint = np.logical_and.reduce([evaluate(f,w) for f in fs])
                    m = int.from_bytes(np.packbits(joint).tobytes(),"big")
                    if len(set(k))!=length or k in old_k or k in occupied or (m and (m in owners or m in existing)):
                        continue
                    if m and m in joint_seen and joint_seen[m]!=s:
                        continue
                    if (not m)!=(kind=="empty") or any(owners.get(v)=="train" for v in k):
                        continue
                    occupied.add(k)
                    if m:
                        joint_seen[m]=s
                    candidates = []
                    for z in range(2**len(q)):
                        literals = [v if (z>>r)&1 else neg(v) for r,v in enumerate(q)]
                        candidates.append(add(literals[0] if len(q)==1 else ("&",*literals)))
                    queries.append(dict(split=s,kind=kind,ids=list(map(add,fs)),q=q,candidates=candidates,
                                        gold=project(joint,q,w).tolist(),joint=f"{m:064x}"))
                    break
                else:
                    raise RuntimeError((s,length,i))
    used = {i for r in pairs+ops+queries for i in r["ids"]+r.get("candidates",[])}
    assert all(sig(texts[i]["ast"])==int(texts[i]["mask"],16) for i in used)
    assert len(texts)-len(old)<=4000
    for name,rows in [("texts",texts),("pairs",pairs),("ops",ops),("queries",queries)]:
        write_rows(OUT/(name+".gz"),rows)
    dump(OUT/"manifest.json",dict(seed=SEED,anchors=anchors,existing_ops=len(children),
         old_used=len(used & set(range(len(old)))),new=len(texts)-len(old),
         distributions={s:dict(Counter(r.get("kind",r.get("op")) for r in pairs+ops+queries if r["split"]==s)) for s in splits},
         sha256={p.name:digest(p) for p in OUT.glob("*.gz") if not p.name.endswith("-test.gz")}))
    print(len(pairs),len(ops),len(queries),len(texts)-len(old),len(children))


if __name__=="__main__":
    build()
