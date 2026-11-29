import argparse
import glob
import json
import os
import sys
from pathlib import Path

import numpy as np
from scipy.stats import wilcoxon

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from utils import ROOT, data_paths, load_config, nrm

RESULTS = ROOT / "results"


def sims(f):
    d = np.load(f)
    E = nrm(d["eeg"].astype(np.float32))
    I = nrm(d["img"].astype(np.float32))
    return np.einsum("irk,jk->rij", E, I)


def acc(S):
    return float((S.argmax(-1) == np.arange(S.shape[-1])).mean() * 100)


def single_trial_fusion(emb, tags):
    res = {}
    for s in range(1, 11):
        for sd in range(3):
            fs = [f"{emb}/{t}_sub{s:02d}_s{sd}.npz" for t in tags]
            if not all(os.path.exists(f) for f in fs):
                continue
            S = [sims(f) for f in fs]
            res[f"{s}_{sd}"] = dict(sub=s, seed=sd, **{t: acc(x) for t, x in zip(tags, S)}, fused=acc(sum(S)))
    for s in range(1, 11):
        for t in tags:
            fs = [f for f in (f"{emb}/{t}_sub{s:02d}_s{sd}.npz" for sd in range(3)) if os.path.exists(f)]
            if len(fs) >= 2:
                res[f"ctrl_{t}_{s}"] = dict(sub=s, model=t, two_seed_ensemble=acc(sims(fs[0]) + sims(fs[1])))
    return res


def averaged_fusion(gallery, tags, seed=0):
    res = {}
    for s in range(1, 11):
        fs = [f"{gallery}/{t}_sub{s:02d}_s{seed}.npz" for t in tags]
        if not all(os.path.exists(f) for f in fs):
            continue
        g = [np.load(f) for f in fs]
        S = sum(nrm(x["eeg_te_avg"].astype(np.float32)) @ nrm(x["img_te"].astype(np.float32)).T for x in g)
        rank = (S > np.diag(S)[:, None]).sum(1)
        P = nrm(g[0]["eeg_te_avg"].astype(np.float32)) @ nrm(g[0]["img_te"].astype(np.float32)).T
        res[f"sub{s:02d}"] = dict(top1=float((rank == 0).mean() * 100), top5=float((rank < 5).mean() * 100),
                                  proj_top1=float((P.argmax(1) == np.arange(len(P))).mean() * 100))
    return res


def per_subject(runs, tag, key="single_top1"):
    out = {}
    for f in glob.glob(f"{runs}/{tag}_sub*_s*.json"):
        b = json.load(open(f))["best"]
        s = int(Path(f).stem.split("_sub")[1][:2])
        out.setdefault(s, []).append(100 * b[key])
    return {s: float(np.mean(v)) for s, v in sorted(out.items())}


def paired(runs, a, b, key="single_top1"):
    A, B = per_subject(runs, a, key), per_subject(runs, b, key)
    subs = sorted(set(A) & set(B))
    d = np.array([A[s] - B[s] for s in subs])
    p = float(wilcoxon(d).pvalue) if len(d) > 1 and np.any(d != 0) else float("nan")
    return dict(a=a, b=b, n=len(subs), mean_a=float(np.mean([A[s] for s in subs])),
                mean_b=float(np.mean([B[s] for s in subs])), diff=float(d.mean()), wins=int((d > 0).sum()), p=p)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--runs", default=str(RESULTS / "retrieval"))
    ap.add_argument("--tags", default="proj,atm")
    ap.add_argument("--compare", default="")
    a = ap.parse_args()
    P = data_paths(load_config(a.config))
    tags = a.tags.split(",")
    if os.path.isdir(P["emb"]):
        r = single_trial_fusion(str(P["emb"]), tags)
        json.dump(r, open(RESULTS / "fusion_single_trial.json", "w"), indent=1)
    if os.path.isdir(P["galleries"]):
        r = averaged_fusion(str(P["galleries"]), tags)
        json.dump(r, open(RESULTS / "fusion_trial_averaged.json", "w"), indent=1)
    for pair in filter(None, a.compare.split(";")):
        x, y = pair.split(",")
        print(json.dumps(paired(a.runs, x, y)))


if __name__ == "__main__":
    main()
