import numpy as np


def ratio(x, y):
    return float(x/y) if y else None


def classification(t, p):
    tn, fp, fn, tp = np.bincount(2*t.astype(int)+p.astype(int), minlength=4).tolist()
    return dict(matrix=[[tn, fp], [fn, tp]], precision=ratio(tp, tp+fp) or 0,
                recall=ratio(tp, tp+fn) or 0, f1=ratio(2*tp, 2*tp+fp+fn) or 0)


def masks(t, p):
    common = (t & p).sum(1)
    union = (t | p).sum(1)
    return dict(n=len(t), bit=float((t == p).mean()),
                balanced=float((p[t].mean() + (~p[~t]).mean())/2) if t.any() and (~t).any() else None,
                exact=float((t == p).all(1).mean()),
                iou=float(np.where(union, common/np.maximum(1, union), 1).mean()))


def answers(items):
    t = np.concatenate([a for a, b in items])
    p = np.concatenate([b for a, b in items])
    sizes = np.array([[a.sum(), b.sum(), (a | b).sum(), (a & b).sum()] for a, b in items])
    true, pred, union, common = sizes.T
    return dict(n=len(items), candidates=len(t), feasible=int(t.sum()), initial=len(t)/len(items),
                true=float(true.mean()), pred=float(pred.mean()), exact=float((union == common).mean()),
                iou=float(np.where(union, common/np.maximum(1, union), 1).mean()),
                exclusion=ratio((t & ~p).sum(), t.sum()), redundant=ratio((~t & p).sum(), (~t).sum()),
                collapse=ratio(((true > 1) & (pred == 1)).sum(), (true > 1).sum()),
                false_empty=ratio(((true > 0) & (pred == 0)).sum(), (true > 0).sum()),
                empty=classification(true == 0, pred == 0))


def calibrate(target, probs):
    options = [.5, .4, .6, .3, .7]
    return max(options, key=lambda threshold: masks(target, probs >= threshold)["balanced"])
