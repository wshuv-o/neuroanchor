import argparse
import os
import sys
from pathlib import Path

import numpy as np
import torch
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from data.things import image_keys, load_images
from utils import DEVICE, POSTERIOR, data_paths, load_config, log

REPO = "Haitao999/things-eeg"
FILES = ("train_avg.npy", "test_avg.npy", "test_single17.npy", "train_img.npy", "test_img.npy")


def fetch_eeg(eeg_dir, subs, tmp):
    from huggingface_hub import hf_hub_download
    for s in subs:
        sd = f"{eeg_dir}/sub-{s:02d}"
        if all(os.path.exists(f"{sd}/{f}") for f in FILES):
            log(f"sub-{s:02d} ready")
            continue
        os.makedirs(sd, exist_ok=True)
        for split in ("test", "train"):
            p = hf_hub_download(REPO, f"Preprocessed_data_250Hz_whiten/sub-{s:02d}/{split}.pt", repo_type="dataset",
                                local_dir=tmp)
            d = torch.load(p, weights_only=False, mmap=True)
            eeg = np.asarray(d["eeg"])[..., 0:250]
            ch = list(d["ch_names"])
            assert eeg.shape[2] == 63, eeg.shape
            if split == "train":
                np.save(f"{sd}/train_avg.npy", eeg.astype(np.float32).mean(1).astype(np.float16))
            else:
                np.save(f"{sd}/test_avg.npy", eeg.astype(np.float32).mean(1).astype(np.float16))
                np.save(f"{sd}/test_single17.npy", eeg[:, :, [ch.index(c) for c in POSTERIOR]].astype(np.float16))
            np.save(f"{sd}/{split}_img.npy", np.asarray(d["img"])[:, 0])
            log(f"sub-{s:02d} {split} {eeg.shape}; stored time vector starts at {d['times'][0]:.3f} s, samples start at onset")
            del d, eeg
            os.remove(p)


@torch.no_grad()
def clip_embeddings(img_dir, dev):
    from model.adapters import load_vith
    from utils import CLIP_MEAN, CLIP_STD
    vis = None
    for split in ("test", "train"):
        f = f"{img_dir}/clip_vith_{split}.npy"
        if os.path.exists(f):
            continue
        if vis is None:
            vis = load_vith().visual.half().to(dev).eval()
        u8 = np.load(f"{img_dir}/{split}_u8.npy", mmap_mode="r")
        out = []
        for i in range(0, len(u8), 64):
            x = torch.from_numpy(np.ascontiguousarray(u8[i:i + 64])).to(dev).float() / 255
            out.append(vis(((x - CLIP_MEAN.to(dev)) / CLIP_STD.to(dev)).half()).float().cpu())
        e = torch.cat(out).numpy()
        np.save(f, e.astype(np.float32))
        log(f"{split}: CLIP ViT-H embeddings {e.shape}, mean norm {np.linalg.norm(e, axis=1).mean():.2f}")


def ground_truth(img_dir, kte):
    out = f"{img_dir}/gt_test224"
    u8 = np.load(f"{img_dir}/test_u8.npy")
    for i, k in enumerate(kte):
        d = f"{out}/{str(k).split('/')[1]}"
        os.makedirs(d, exist_ok=True)
        Image.fromarray(u8[i].transpose(1, 2, 0)).save(f"{d}/{i:03d}.png")
    log(f"ground-truth test images: {out}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--subs", default="1,2,3,4,5,6,7,8,9,10")
    ap.add_argument("--tmp", default="tmp_download")
    ap.add_argument("--steps", default="eeg,images,clip,gt")
    a = ap.parse_args()
    cfg = load_config(a.config)
    P = data_paths(cfg)
    subs = [int(x) for x in a.subs.split(",")]
    steps = a.steps.split(",")
    os.makedirs(P["eeg"], exist_ok=True)
    if "eeg" in steps:
        fetch_eeg(str(P["eeg"]), subs, a.tmp)
    ktr, kte = image_keys(str(P["eeg"]), subs[0])
    if "images" in steps:
        load_images(str(P["images"]), ktr, f"{P['images']}/train_u8.npy")
        load_images(str(P["images"]), kte, f"{P['images']}/test_u8.npy")
    if "clip" in steps:
        clip_embeddings(str(P["images"]), DEVICE)
    if "gt" in steps:
        ground_truth(str(P["images"]), kte)


if __name__ == "__main__":
    main()
