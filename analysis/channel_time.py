import argparse
import json
import os
import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from analysis.signal_quality import identify
from data.things import load_single17
from utils import POSTERIOR, ROOT, data_paths, load_config, log

SPLITS = 20


def score(X, chans, rng):
    accs = []
    for _ in range(SPLITS):
        r = rng.randint(X.shape[1])
        P = X[:, r][:, chans]
        T = (X.sum(1) - X[:, r]) / (X.shape[1] - 1)
        accs.append(identify(P.reshape(200, -1), T[:, chans].reshape(200, -1)))
    return float(np.mean(accs))


def figure(res, quality_dir, out):
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    import mne
    from mne.channels.layout import _find_topomap_coords
    subs = [str(s) for s in range(1, 11)]
    single = np.array([res[s]["single"] for s in subs]) * 100
    loo = np.array([res[s]["loo_drop"] for s in subs]) * 100
    info = mne.create_info(POSTERIOR, 250, "eeg")
    info.set_montage("standard_1020")
    xy = _find_topomap_coords(info, picks=list(range(len(POSTERIOR))), sphere=0.095) * 1000
    fig, ax = plt.subplots(1, 3, figsize=(11, 3.0), gridspec_kw=dict(width_ratios=[1, 1, 1.3]))
    for a, v, t, cmap in ((ax[0], single.mean(0), "(a) single-channel $Q$ (%)", "viridis"),
                          (ax[1], loo.mean(0), "(b) drop in $Q$ without the channel (pp)", "magma")):
        th = np.linspace(0, 2 * np.pi, 300)
        a.plot(95 * np.cos(th), 95 * np.sin(th), color="#555", lw=1)
        sc = a.scatter(xy[:, 0], xy[:, 1], c=v, s=150, cmap=cmap, edgecolors="#222", linewidths=0.6,
                       vmin=min(0, v.min()), vmax=v.max(), zorder=3)
        for (x, y), c in zip(xy, POSTERIOR):
            a.text(x, y - 7, c, ha="center", va="top", fontsize=5.8, color="#222", zorder=4)
        a.set_xlim(-72, 72)
        a.set_ylim(-80, 4)
        a.set_aspect("equal")
        a.axis("off")
        cb = plt.colorbar(sc, ax=a, fraction=0.035, pad=0.02)
        cb.ax.tick_params(labelsize=7)
        a.set_title(t, fontsize=9)
    for s in subs:
        d = json.load(open(f"{quality_dir}/sub{int(s):02d}.json"))
        ax[2].plot(d["t_ms"], 100 * np.array(d["time"]["1"]), lw=1.1, alpha=0.8, label=f"sub-{int(s):02d}")
    ax[2].set_xlabel("window centre (ms after onset)")
    ax[2].set_ylabel("$Q$, 100 ms window (%)")
    ax[2].set_title("(c) time course of $Q$", fontsize=9)
    ax[2].axvline(146, color="k", ls="--", lw=0.8)
    ax[2].axhline(0.5, color="#888", lw=0.8)
    ax[2].legend(fontsize=6, ncol=2, frameon=False)
    ax[2].spines[["top", "right"]].set_visible(False)
    fig.tight_layout()
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=200, bbox_inches="tight")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--out", default=str(ROOT / "results" / "channel_time.json"))
    ap.add_argument("--quality", default=str(ROOT / "results" / "signal_quality"))
    ap.add_argument("--figure", default=str(ROOT / "figures" / "fig_regions"))
    a = ap.parse_args()
    P = data_paths(load_config(a.config))
    res = json.load(open(a.out)) if os.path.exists(a.out) else {}
    for s in range(1, 11):
        if str(s) in res:
            continue
        X = load_single17(str(P["eeg"]), s)[..., :175]
        rng = np.random.RandomState(s)
        full = score(X, list(range(17)), rng)
        loo = [full - score(X, [c for c in range(17) if c != k], rng) for k in range(17)]
        single = [score(X, [k], rng) for k in range(17)]
        res[str(s)] = dict(full=full, loo_drop=loo, single=single)
        json.dump(res, open(a.out, "w"))
        log(f"sub-{s:02d}: Q {100 * full:.1f} | best single channel {POSTERIOR[int(np.argmax(single))]} {100 * max(single):.1f}")
    figure(res, a.quality, a.figure)


if __name__ == "__main__":
    main()
