"""Final projection, robustness checks and same-device timings."""
from collections import defaultdict
import time

import numpy as np
import torch

from data import ROOT, dump, evaluate, project, read_rows, worlds, write_rows
from e2 import OUT, load, settings
from metrics import answers, masks
from models import inputs


def timing(fn):
    for _ in range(5):
        fn()
    times = []
    for _ in range(40):
        start = time.perf_counter_ns()
        fn()
        times.append((time.perf_counter_ns()-start)/1000)
    return {"median_us":float(np.median(times)), "p95_us":float(np.percentile(times,95))}


def speed(x, w, questions, model, threshold):
    # All candidates use the same padded projection for a given batch.
    codes = np.stack([w[:, q].astype(int) @ (1 << np.arange(len(q))) for q in questions])
    indices = torch.from_numpy(codes)

    def projection(mask):
        return torch.zeros(len(mask), 8, dtype=torch.bool).scatter_reduce_(
            1, indices, mask, reduce="amax")

    def encode(a):
        return model.encoder(a.float()) if model else a

    def fold(z):
        return model.fold(z) if model else z.all(1)

    def finish(state):
        decoded = model.decoder(state).sigmoid() >= threshold if model else state
        return projection(decoded)

    z = encode(x)
    state = fold(z)
    return dict(batch=len(x), input_bytes=x.numel()*x.element_size(), state_bytes=state.numel()*state.element_size(),
                encoded_bytes=z.numel()*z.element_size(), encode=timing(lambda: encode(x)),
                combine=timing(lambda: fold(z)), decode_project=timing(lambda: finish(state)),
                end_to_end=timing(lambda: finish(fold(encode(x)))),
                cached_premises=timing(lambda: finish(fold(z))),
                cached_joint=timing(lambda: finish(state)))


def uncertainty(t):
    if not t.any():
        return "empty"
    if t.all():
        return "free"
    if t.sum()==1:
        return "unique"
    return "few" if t.sum()==2 else "many"


def group_keys(row, length):
    task = "task_" + row["kind"]
    category = "uncertainty_" + row["uncertainty"]
    return ["all", task, f"length{length}", category, "needed"+str(row["needed"]),
            "shared"+str(row["shared"]), f"{length}-{task}", f"{length}-{category}"]


def tasks(n, w):
    result = defaultdict(list)
    for i, row in enumerate(read_rows(ROOT / f"cp0/tasks{n}.gz")):
        if row["split"] != "test":
            continue
        fs = row["fs"]
        x = np.stack([evaluate(f,w) for f in fs])
        t = project(x.all(0),row["q"],w)
        needed = sum(not np.array_equal(t,project(np.delete(x,j,0).all(0),row["q"],w))
                     for j in range(len(x)))
        variable_sets = [set(variables(f)) for f in fs]
        shared = sum(sum(j in s for s in variable_sets)>1 for j in range(n))
        unused = sorted(set(range(n)).difference(*variable_sets).difference(row["q"]))
        row.update(id=i, needed=needed, shared=shared, uncertainty=uncertainty(t),
                   irrelevant=unused[0] if unused else None)
        result[len(fs)].append(row)
    return result


def variables(f):
    if isinstance(f,int):
        yield f
    else:
        for item in f[1:]:
            yield from variables(item)


def states(x, model, threshold):
    if model is None:
        z = x
        combine = torch.logical_and
        decode = lambda s:s
    else:
        z = model.encoder(x.float())
        combine = model.combine
        decode = lambda s:model.decoder(s).sigmoid() >= threshold
    state = z[:,0]
    prefix = [decode(state)]
    for item in z[:,1:].unbind(1):
        state = combine(state,item)
        prefix.append(decode(state))
    reverse = model.fold(z.flip(1)) if model else x.flip(1).all(1)
    tree = model.fold(z,tree=True) if model else x.all(1)
    duplicate = combine(state,state)
    repeat = combine(state,z[:,0])
    left = combine(combine(z[:,0],z[:,1]),z[:,2]) if z.size(1)>2 else None
    right = combine(z[:,0],combine(z[:,1],z[:,2])) if z.size(1)>2 else None
    variants = dict(reverse=reverse, tree=tree, idempotent=duplicate, repeat=repeat)
    diff = {key:(value.float()-state.float()).abs().amax(1).numpy() for key,value in variants.items()}
    if left is not None:
        diff["associative"] = (left.float()-right.float()).abs().amax(1).numpy()
    diff["commutative"] = (combine(z[:,0],z[:,1]).float()-combine(z[:,1],z[:,0]).float()).abs().amax(1).numpy()
    return torch.stack(prefix,1).numpy(), {k:decode(v).numpy() for k,v in variants.items()},diff


def compact(mask):
    return np.flatnonzero(mask).tolist()


@torch.inference_mode()
def evaluate_model(n, w, data, mode, d):
    name = f"{n}-{mode}-{d}"
    model, threshold = load(n,mode,d) if mode!="oracle" else (None,None)
    groups = defaultdict(list)
    checks = defaultdict(list)
    traces = []
    timings = {}
    reconstruction = {}
    for length, rows in data.items():
        timings[length] = speed(inputs(rows[:16],w).bool(),w,[r["q"] for r in rows[:16]],model,threshold)
        recon_true, recon_pred = [], []
        for start in range(0,len(rows),32):
            batch = rows[start:start+32]
            x = inputs(batch,w).bool()
            prefix, variants, diff = states(x,model,threshold)
            extra = torch.from_numpy(np.stack([w[:,r["irrelevant"] or 0] for r in batch]))
            augmented = torch.cat([x,extra[:,None]],1)
            extra_pred = (model(augmented.float()).sigmoid() >= threshold if model else augmented.all(1)).numpy()
            true = np.logical_and.accumulate(x.numpy(),axis=1)
            recon_true.append(true[:,0])
            recon_pred.append(prefix[:,0])
            for i,row in enumerate(batch):
                q = row["q"]
                ts = [project(m,q,w) for m in true[i]]
                ps = [project(m,q,w) for m in prefix[i]]
                t,p = ts[-1],ps[-1]
                assert uncertainty(t)==row["uncertainty"]
                for key in group_keys(row,length):
                    groups[key].append((t,p))
                other = row["other"]
                alt = (project(true[i,-1],other,w),project(prefix[i,-1],other,w))
                groups["change_Q"].append(alt)
                v = {k:project(arr[i],q,w) for k,arr in variants.items()}
                if row["irrelevant"] is not None:
                    assert np.array_equal(t, project(true[i,-1] & extra[i].numpy(),q,w))
                    v["irrelevant"] = project(extra_pred[i],q,w)
                for k,value in v.items():
                    checks[k+"_changed"].append(bool((value!=p).any()))
                    groups["variant_"+k].append((t,value))
                for k,value in diff.items():
                    checks[k+"_latent_gt_1e-6"].append(bool(value[i]>1e-6))
                for j,(a,b) in enumerate(zip(ts,ps)):
                    groups[f"L{length}_step{j+1}"].append((a,b))
                    if j:
                        changed = bool((b & ~ps[j-1]).any())
                        checks["nonmonotone"].append(changed)
                        checks[f"L{length}_step{j+1}_nonmonotone"].append(changed)
                        if np.array_equal(a,ts[j-1]):
                            checks["unchanged_truth_changed_prediction"].append(bool((b!=ps[j-1]).any()))
                traces.append(dict(id=row["id"],kind=row["kind"],q=q,other=other,needed=row["needed"],
                                   shared=row["shared"],irrelevant=row["irrelevant"],uncertainty=row["uncertainty"],length=length,
                                   true=list(map(compact,ts)),pred=list(map(compact,ps)),
                                   changed_q=list(map(compact,alt)),variants={k:compact(m) for k,m in v.items()},
                                   latent_delta={k:float(value[i]) for k,value in diff.items()}))
        reconstruction[length] = masks(np.concatenate(recon_true),np.concatenate(recon_pred))
    result = {k:answers(v) for k,v in groups.items()}
    if not model:
        assert result["all"]["exact"] == 1
    dump(OUT / (name+"-metrics.json"),dict(answers=result,first_reconstruction=reconstruction,
         checks={k:[sum(v),len(v)] for k,v in checks.items()},speed=timings))
    write_rows(OUT / (name+"-traces.gz"),traces)
    print(name,result["all"]["exact"],result["all"]["exclusion"],flush=True)
    return result["all"]


if __name__=="__main__":
    start = time.perf_counter()
    summary = {}
    for n in (8,4,10,12):
        w = worlds(n)
        data = tasks(n,w)
        for mode,d in [("oracle", 2**n),*settings(n)]:
            summary[f"{n}-{mode}-{d}"] = evaluate_model(n,w,data,mode,d)
    summary["eval_seconds"] = time.perf_counter()-start
    dump(OUT / "summary.json",summary)
