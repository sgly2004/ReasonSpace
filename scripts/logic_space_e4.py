"""Single relation-supervised fit. Run beside the verified Issue 1 caches."""
import json
import time
from collections import Counter, defaultdict
from pathlib import Path

import numpy as np
import torch
from torch.nn import functional as F

from data import ROOT, digest, dump, evaluate, project, read_rows, structure, worlds, write_rows
from metrics import answers, classification
from models import probe

start = time.monotonic()
cfg = json.loads(Path(__file__).with_name("e4_config.json").read_text())
out = ROOT.parent/"issue2/e4"
manifest = json.loads((out/"manifest.json").read_text())
for file, sha in manifest["sha256"].items():
    assert digest(out/file)==sha
texts, pairs, ops, queries = [read_rows(out/(name+".gz")) for name in ("texts","pairs","ops","queries")]
old = json.loads((ROOT/"e1/encoder.json").read_text())
new = json.loads((out/"encoder.json").read_text())
assert digest(out/"texts.gz")==new["inputs"]
arrays = []
for path, meta in [(Path("runs/e1.npy"),old),(Path("runs/e4.npy"),new)]:
    assert digest(path)==meta["vectors_sha256"]
    arrays.append(np.load(path))
vectors = torch.from_numpy(np.concatenate(arrays))
assert vectors.shape==(len(texts),2560)
assert torch.allclose(vectors.norm(dim=1),torch.ones(len(texts)),atol=1e-5)
w = worlds(8)
torch.manual_seed(cfg["seed"])
shapes = [structure(t["ast"]) for t in texts]
signatures = [t["mask"] for t in texts]


def select(rows, split):
    return [r for r in rows if r["split"]==split]


def shape(row):
    return tuple(sorted(shapes[i] for i in row["ids"][:2]))


def indices(rows):
    return torch.tensor([r["ids"] for r in rows])


# Exclude held-out pairs sharing training pair/operation skeletons before any fitting.
train_shapes = {shape(r) for r in select(pairs+ops,"train")}
pairs = [r for r in pairs if r["split"]=="train" or r["kind"]=="anchor" or shape(r) not in train_shapes]
ops = [r for r in ops if r["split"]=="train" or shape(r) not in train_shapes]
anchors = manifest["anchors"]
common = {signatures[i] for i in anchors}
train_sig = {signatures[i] for r in select(pairs+ops,"train") for i in r["ids"]} - common
assert not train_sig.intersection(r["joint"] for r in queries)
for s in ["val","test"]:
    held = select(pairs+ops,s)
    assert not train_sig.intersection(signatures[i] for r in held for i in r["ids"])
    assert not any(shape(r) in train_shapes for r in held if r.get("kind")!="anchor")
    assert not any(tuple(sorted(shapes[i] for i in r["ids"])) in train_shapes for r in select(queries,s))
for r in pairs:
    a,b = [int(signatures[i],16) for i in r["ids"]]
    assert r["y"]==[a==b,a&~b==0,b&~a==0,a&b==0]
for r in ops:
    a,b,c,d = [int(signatures[i],16) for i in r["ids"]]
    assert c!=d and c=={"&":a&b,"|":a|b,"!":a^((1<<256)-1)}[r["op"]]
for r in queries:
    joint = np.logical_and.reduce([evaluate(texts[i]["ast"],w) for i in r["ids"]])
    candidates = np.stack([evaluate(texts[i]["ast"],w) for i in r["candidates"]])
    assert (candidates.sum(0)==1).all()
    assert (candidates & joint).any(1).tolist()==r["gold"]
    assert project(joint,r["q"],w).tolist()==r["gold"]

train = select(pairs,"train")
pr = indices(train)
target = torch.tensor([r["y"] for r in train])
operations = select(ops,"train")
op_ids = indices(operations)
op_types = torch.tensor(["&|!".index(r["op"]) for r in operations])
net = probe("mlp")
optimizer = torch.optim.AdamW(net.parameters(),lr=cfg["lr"])
batch = cfg["batch"]
margin = cfg["margin"]


def transform(idx):
    return net(vectors[idx]*cfg["input_scale"]).sigmoid()


def objective(p,o):
    a,b = transform(pr[p]).unbind(1)
    eq,ab,ba,conflict = target[p].unbind(1)
    losses = [torch.where(eq,(a-b).square().mean(1),F.relu(margin-(a-b).abs().mean(1)))]
    for left,right,subset in [(a,b,ab),(b,a,ba)]:
        delta = F.relu(left-right)
        losses.append(torch.where(subset,delta.square().mean(1),F.relu(margin-delta.amax(1))))
    joint = torch.minimum(a,b)
    losses.append(torch.where(conflict,joint.square().mean(1),F.relu(margin-joint.amax(1))))
    u,v,z = transform(op_ids[o,:3]).unbind(1)
    prediction = torch.stack([torch.minimum(u,v),torch.maximum(u,v),1-u])[op_types[o],torch.arange(len(o))]
    top,bottom = transform(anchors)
    return torch.stack([l.mean() for l in losses]+[F.mse_loss(prediction,z),
                        ((1-top).square().mean()+bottom.square().mean())/2])


def binary(y,score,threshold):
    y = np.asarray(y,bool)
    score = np.asarray(score)
    pos,neg = score[y],np.sort(score[~y])
    auc = None
    if len(pos) and len(neg):
        auc = float((np.searchsorted(neg,pos)+np.searchsorted(neg,pos,"right")).mean()/2/len(neg))
    def dist(x):
        return [len(x),float(x.mean()),float(x.std()),*np.quantile(x,[.05,.5,.95]).tolist()] if len(x) else [0]
    return dict(auc=auc,positive=dist(pos),negative=dist(neg),threshold=threshold,
                **classification(y,score>=threshold))


def tune(y,scores):
    return float(max(np.linspace(-1,1,401),key=lambda t:classification(y,scores>=t)["f1"]))


def relation_scores(z,rows):
    a,b = z[indices(rows)].unbind(1)
    ab = (a-b).relu().amax(1)
    ba = (b-a).relu().amax(1)
    overlap = torch.minimum(a,b).amax(1)
    eq,forward,backward,conflict = np.array([r["y"] for r in rows]).T
    return dict(eq=(eq,-(a-b).abs().mean(1).numpy()),strict_ab=(forward & ~eq,(ba-ab).numpy()),
                strict_ba=(backward & ~eq,(ab-ba).numpy()),conflict=(conflict,-overlap.numpy()),
                compatible=(~conflict,overlap.numpy()),subset_ab=(forward,-ab.numpy()),subset_ba=(backward,-ba.numpy()))


def evaluate_pairs(z,name):
    val = [r for r in select(pairs,"val") if r["kind"]!="anchor"]
    test = select(pairs,"test")
    normal = np.array([r["kind"]!="anchor" for r in test])
    def scores(rows):
        if name=="cosine":
            a,b = z[indices(rows)].unbind(1)
            return {"eq":(np.array([r["y"][0] for r in rows]),(a*b).sum(1).numpy())}
        return relation_scores(z,rows)
    thresholds = {k:tune(*v) for k,v in scores(val).items()}
    result = {}
    for k,(y,s) in scores(test).items():
        result[k] = {tag:binary(y[g],s[g],thresholds[k]) for tag,g in [("core",normal),("anchors",~normal)]}
        for r,value in zip(test,s):
            r.setdefault(name,{})[k] = float(value)
    return result


def evaluate_ops(z,name):
    test = select(ops,"test")
    a,b,c,d = z[indices(test)].unbind(1)
    result = {}
    for op,value in [("&",torch.minimum(a,b)),("|",torch.maximum(a,b)),("!",1-a)]:
        g = np.array([r["op"]==op for r in test])
        good,bad = [(value-x).abs().mean(1).numpy()[g] for x in (c,d)]
        result[op] = dict(n=len(good),correct_distance=float(good.mean()),wrong_distance=float(bad.mean()),
                          win=float((good<bad).mean()),tie=float((good==bad).mean()))
        for r,u,v in zip([r for r in test if r["op"]==op],good,bad):
            r[name] = [float(u),float(v)]
    return result


def infer(z,rows):
    values = []
    for row in rows:
        state = z[row["ids"]].amin(0)
        scores = torch.minimum(state,z[row["candidates"]]).amax(1)
        values.append((scores.numpy(),float(state.max())))
    return values


def evaluate_queries(z,baseline):
    val,test = [select(queries,s) for s in ["val","test"]]
    calibration = infer(z,val)
    threshold = tune(np.concatenate([r["gold"] for r in val]),np.concatenate([s for s,_ in calibration]))
    empty_t = tune(np.array([not any(r["gold"]) for r in val]),-np.array([v for _,v in calibration]))
    summary = defaultdict(lambda:defaultdict(list))
    for r,(s,v) in zip(test,infer(z,test)):
        truth = np.array(r["gold"])
        length = len(r["ids"])
        group = "empty" if not truth.any() else "all" if truth.all() else "unique" if truth.sum()==1 else "partial"
        r.update(scores=s.tolist(),state_max=v,empty_detected=bool(-v>=empty_t))
        e1 = project(baseline[r["ids"]].all(0),r["q"],w)
        for name,p in [("E4",s>=threshold),("E1",e1),("keep",np.ones_like(truth)),("oracle",truth)]:
            r[name] = p.tolist()
            for key in ["total",f"L{length}","task_"+r["kind"],"class_"+group]:
                summary[name][key].append((truth,p))
    return dict(threshold=threshold,empty_score_threshold=empty_t,
                empty_detection=classification(np.array([not any(r["gold"]) for r in test]),
                                               np.array([r["empty_detected"] for r in test])),
                empty_disagreement=sum(r["empty_detected"]==any(r["E4"]) for r in test),
                metrics={name:{k:answers(v) for k,v in groups.items()} for name,groups in summary.items()})


if __name__=="__main__":
    checkpoint = Path("runs/mlp.pt")
    prior = json.loads((ROOT/"e1/training.json").read_text())["mlp"]
    assert digest(checkpoint)==prior["sha256"]
    ref = probe("mlp")
    ref.load_state_dict(torch.load(checkpoint,map_location="cpu",weights_only=True))
    with torch.no_grad():
        base = torch.cat([ref(v*50).sigmoid() for v in vectors.split(128)])>=prior["threshold"]
    loss = objective(torch.arange(8),torch.arange(8))
    loss.sum().backward()
    grad = float(torch.nn.utils.clip_grad_norm_(net.parameters(),5,error_if_nonfinite=True))
    assert grad>0
    with torch.no_grad():
        assert len(infer(transform(torch.arange(len(texts))),select(queries,"val")[:4]))==4
    print("checks passed",grad,flush=True)
    history = []
    for epoch in range(cfg["epochs"]):
        steps = torch.randperm(len(pr))
        order = torch.cat([torch.randperm(len(operations)) for _ in range(1+len(pr)//len(operations))])
        total = torch.zeros(6)
        for j,p in enumerate(steps.split(batch)):
            optimizer.zero_grad()
            loss = objective(p,order[j*batch:j*batch+len(p)])
            loss.sum().backward()
            optimizer.step()
            total += loss.detach()*len(p)
        history.append((total/len(pr)).tolist())
    weight = Path("runs/issue2-e4.pt")
    torch.save(net.state_dict(),weight)
    with torch.inference_mode():
        z = torch.cat([transform(idx) for idx in torch.arange(len(texts)).split(128)])
        test_z = z[indices(select(pairs,"test")).flatten().unique()]
        sd = test_z.std(0)
        result = dict(gradient=grad,history=history,weight=str(weight),sha256=digest(weight),
                      reference_sha=digest(checkpoint),variance=float(sd.square().mean()),
                      active_std_gt_001=int((sd>.01).sum()),anchor_means=z[anchors].mean(1).tolist(),
                      relations={k:evaluate_pairs(v,k) for k,v in [("E4",z),("E1",base.float()),("cosine",vectors)]},
                      operations={k:evaluate_ops(v,k) for k,v in [("E4",z),("E1",base.float())]},
                      queries=evaluate_queries(z,base.numpy()),seconds=time.monotonic()-start)
    for name,rows in [("pairs",pairs),("ops",ops),("queries",queries)]:
        write_rows(out/(name+"-test.gz"),select(rows,"test"))
        result[name+"_counts"] = {s:dict(Counter(r.get("kind",r.get("op")) for r in select(rows,s)))
                                  for s in ["train","val","test"]}
    dump(out/"metrics.json",result)
    print(result["queries"]["metrics"]["E4"]["total"])
