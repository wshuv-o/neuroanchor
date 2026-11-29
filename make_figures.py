import argparse
import os
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from PIL import Image

from utils import ROOT, data_paths, load_config


class Recon:
    def __init__(self, test_dir, recon_dir, sub):
        self.test = sorted(Path(test_dir).iterdir())
        self.recon_dir = Path(recon_dir)
        self.sub = sub

    def seen(self, i):
        return Image.open(next(self.test[i].iterdir())).convert("RGB")

    def name(self, i):
        return self.test[i].name.split("_", 1)[1].replace("_", " ").rstrip("0123456789")

    def recon(self, tag, kind, i):
        return Image.open(self.recon_dir / f"img_{tag}_sub{self.sub:02d}/{kind}/{i:03d}.png").convert("RGB")


def grid(D, rows, idx, out, cell=1.0, label_w=1.0, names=True):
    fig, ax = plt.subplots(len(rows), len(idx), figsize=(label_w + cell * len(idx), cell * len(rows) + 0.25),
                           gridspec_kw=dict(wspace=0.03, hspace=0.05))
    ax = np.atleast_2d(ax)
    for r, (label, get) in enumerate(rows):
        for c, i in enumerate(idx):
            a = ax[r, c]
            a.imshow(get(i).resize((256, 256), Image.LANCZOS))
            a.set_xticks([])
            a.set_yticks([])
            for s in a.spines.values():
                s.set_linewidth(0.6)
                s.set_color("#999999")
            if c == 0:
                a.set_ylabel(label, fontsize=8, rotation=0, ha="right", va="center", labelpad=6)
            if r == 0 and names:
                a.set_title(D.name(i), fontsize=7, pad=2)
    for ext in ("pdf", "png"):
        fig.savefig(f"{out}.{ext}", dpi=220, bbox_inches="tight")
    plt.close(fig)
    print("wrote", out)


def clip_similarity(D, tag, n=200):
    import open_clip
    import torch
    m, _, pre = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    m.eval()
    out = []
    with torch.no_grad():
        e = lambda ims: torch.nn.functional.normalize(m.encode_image(torch.stack([pre(x) for x in ims])), dim=1)
        for j in range(0, n, 20):
            r = range(j, min(n, j + 20))
            out.append((e([D.recon(tag, "avg", i) for i in r]) * e([D.seen(i) for i in r])).sum(1).numpy())
    return np.concatenate(out)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("what", choices=["teaser", "qual", "fail", "first"])
    ap.add_argument("--config", default="config/reconstruct.yaml")
    ap.add_argument("--sub", type=int, default=8)
    ap.add_argument("--tag", default="anchor_s90")
    ap.add_argument("--idx", default="2,3,17,56,58,98,100,175,177")
    ap.add_argument("--start", type=int, default=0)
    ap.add_argument("--n", type=int, default=8)
    ap.add_argument("--out", default=str(ROOT / "figures"))
    a = ap.parse_args()
    P = data_paths(load_config(a.config))
    D = Recon(P["images"] / "test_images", P["recon"], a.sub)
    seen = ("Seen", D.seen)
    avg = ("NeuroAnchor\n(80-trial average)", lambda i: D.recon(a.tag, "avg", i))
    single = ("NeuroAnchor\n(single trial)", lambda i: D.recon(a.tag, "single", i))
    if a.what in ("teaser", "fail"):
        f = Path(a.out) / f"clip_similarity_sub{a.sub:02d}.npy"
        c = np.load(f) if f.exists() else clip_similarity(D, a.tag)
        np.save(f, c)
        o = np.argsort(c)
        if a.what == "teaser":
            grid(D, [seen, ("NeuroAnchor", lambda i: D.recon(a.tag, "avg", i))], [int(i) for i in o[::-1][:10]],
                 f"{a.out}/fig_teaser", label_w=0.9)
        else:
            grid(D, [seen, ("NeuroAnchor", lambda i: D.recon(a.tag, "avg", i))],
                 [int(i) for i in o[:8]] + [int(i) for i in o[-8:][::-1]], f"{a.out}/fig_fail", cell=0.95, label_w=0.9)
    elif a.what == "qual":
        grid(D, [seen, avg, single], [int(x) for x in a.idx.split(",")], f"{a.out}/fig_qual", cell=1.25, label_w=1.1)
    else:
        grid(D, [seen, avg, single], list(range(a.start, a.start + a.n)), f"{a.out}/fig_unselected_{a.start}",
             cell=1.25, label_w=1.1)


if __name__ == "__main__":
    main()
