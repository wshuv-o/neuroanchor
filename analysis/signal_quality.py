import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.things import load_single17
from utils import ROOT, data_paths, load_config, log


def identify(P, T):
    z = lambda x: (x - x.mean(1, keepdims=True)) / (x.std(1, keepdims=True) + 1e-8)
    P = P - P.mean(0, keepdims=True)
    T = T - T.mean(0, keepdims=True)
    C = z(P) @ z(T).T / P.shape[1]
    return float((C.argmax(1) == np.arange(len(P))).mean())


def fano_bits(acc, k=200):
    pe = 1 - acc
    h = 0.0 if pe in (0, 1) else -(pe * np.log2(pe) + (1 - pe) * np.log2(1 - pe))
    return max(0.0, np.log2(k) - h - pe * np.log2(k - 1))


def template_score(X, ns, splits, win, step, rng):
    R = X.shape[1]
    full = slice(0, 175)
    starts = list(range(0, X.shape[-1] - win + 1, step))
    res = dict(ns=ns, full={}, full_matched={}, time={}, t_ms=[(st + win / 2) * 4 for st in starts])
    for n in ns:
        accs, accs_m, accs_t = [], [], []
        for _ in range(splits):
            perm = rng.permutation(R)
            pa, pb = perm[:n], perm[n:]
            Pm, Tm = X[:, pa].mean(1), X[:, pb].mean(1)
            accs.append(identify(Pm[..., full].reshape(200, -1), Tm[..., full].reshape(200, -1)))
            if 2 * n <= R:
                Tn = X[:, perm[n:2 * n]].mean(1)
                accs_m.append(identify(Pm[..., full].reshape(200, -1), Tn[..., full].reshape(200, -1)))
            accs_t.append([identify(Pm[..., st:st + win].reshape(200, -1), Tm[..., st:st + win].reshape(200, -1))
                           for st in starts])
        res["full"][n] = [float(np.mean(accs)), float(np.std(accs))]
        res["full_matched"][n] = [float(np.mean(accs_m)), float(np.std(accs_m))] if accs_m else None
        res["time"][n] = np.mean(accs_t, 0).tolist()
    return res


def half_score(X, reps, k, splits, rng):
    acc = []
    for _ in range(splits):
        p = rng.permutation(reps)
        acc.append(identify(X[:, p[0], :, :175].reshape(200, -1), X[:, p[1:1 + k]].mean(1)[..., :175].reshape(200, -1)))
    return 100 * float(np.mean(acc))


# Table 3: Q in fixed windows (samples at 250 Hz from image onset)
WINDOWS = {"0-100": (0, 25), "0-200": (0, 50), "0-300": (0, 75), "0-500": (0, 125), "0-700": (0, 175),
           "200-400": (50, 100), "400-600": (100, 150), "200-700": (50, 175)}


def window_scores(X, splits, rng):
    """Q in each window with the probe draws of template_score for n=1, so the 0-700 ms value equals Q."""
    acc = {w: [] for w in WINDOWS}
    for _ in range(splits):
        perm = rng.permutation(X.shape[1])
        P, T = X[:, perm[0]], X[:, perm[1:]].mean(1)
        for w, (a, b) in WINDOWS.items():
            acc[w].append(identify(P[..., a:b].reshape(len(P), -1), T[..., a:b].reshape(len(T), -1)))
    return {w: 100 * float(np.mean(v)) for w, v in acc.items()}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--subs", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--ns", default="1,2,4,8,16,32,40")
    ap.add_argument("--splits", type=int, default=20)
    ap.add_argument("--win", type=int, default=25)
    ap.add_argument("--step", type=int, default=12)
    ap.add_argument("--out", default=str(ROOT / "results" / "signal_quality"))
    a = ap.parse_args()
    P = data_paths(load_config(a.config))
    os.makedirs(a.out, exist_ok=True)
    rel, windows = [], {}
    for s in [int(x) for x in a.subs.split(",")]:
        X = load_single17(str(P["eeg"]), s)
        windows[str(s)] = window_scores(X, a.splits, np.random.RandomState(s))
        f = f"{a.out}/sub{s:02d}.json"
        if not os.path.exists(f):
            r = template_score(X, [int(x) for x in a.ns.split(",")], a.splits, a.win, a.step, np.random.RandomState(s))
            r["sub"] = s
            json.dump(r, open(f, "w"))
        r = json.load(open(f))
        q = r["full"]["1"][0]
        rng = np.random.RandomState(100 + s)
        h1, h2 = np.arange(40), np.arange(40, 80)
        rel.append(dict(sub=s, Q=100 * q, half1=half_score(X, h1, 39, 40, rng), half2=half_score(X, h2, 39, 40, rng),
                        **{f"k{k}": half_score(X, h1, k, 40, rng) for k in (4, 9, 19)}))
        log(f"sub-{s:02d}: Q {100 * q:.1f}% ({fano_bits(q):.2f} bits), halves {rel[-1]['half1']:.1f} / {rel[-1]['half2']:.1f}")
    json.dump(rel, open(f"{a.out}/reliability.json", "w"), indent=1)
    json.dump(windows, open(f"{a.out}/windows.json", "w"), indent=1)
    from scipy import stats
    h1 = np.array([r["half1"] for r in rel])
    h2 = np.array([r["half2"] for r in rel])
    if len(rel) > 2:
        log(f"disjoint halves: Pearson {stats.pearsonr(h1, h2)[0]:.2f}, Spearman {stats.spearmanr(h1, h2)[0]:.2f}")


if __name__ == "__main__":
    main()
