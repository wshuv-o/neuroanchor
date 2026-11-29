import os

import numpy as np
import torch
from PIL import Image

from utils import POSTERIOR_IDX, log


def subject_dir(eeg_dir, sub):
    return f"{eeg_dir}/sub-{sub:02d}"


def image_keys(eeg_dir, sub):
    sd = subject_dir(eeg_dir, sub)
    return (list(np.load(f"{sd}/train_img.npy", allow_pickle=True)),
            list(np.load(f"{sd}/test_img.npy", allow_pickle=True)))


def load_subject(eeg_dir, sub, window, dev):
    sd = subject_dir(eeg_dir, sub)
    w = slice(*window)
    chs = POSTERIOR_IDX
    if os.path.exists(f"{sd}/train_eeg.npy"):
        def avg_chunks(arr):
            out = np.empty((arr.shape[0], len(chs), w.stop - w.start), np.float16)
            for i in range(0, arr.shape[0], 512):
                out[i:i + 512] = arr[i:i + 512][:, :, chs, w].astype(np.float32).mean(1)
            return out
        Xtr = torch.from_numpy(avg_chunks(np.load(f"{sd}/train_eeg.npy", mmap_mode="r"))).to(dev)
        raw = np.load(f"{sd}/test_eeg.npy", mmap_mode="r")
        Xte = torch.from_numpy(avg_chunks(raw)).float().to(dev)
        Xsingle = torch.from_numpy(np.ascontiguousarray(raw[:, :, chs, w])).to(dev)
    else:
        Xtr = torch.from_numpy(np.ascontiguousarray(np.load(f"{sd}/train_avg.npy", mmap_mode="r")[:, chs, w])).to(dev)
        Xte = torch.from_numpy(np.load(f"{sd}/test_avg.npy")[:, chs, w].astype(np.float32)).to(dev)
        s17 = np.load(f"{sd}/test_single17.npy", mmap_mode="r")
        Xsingle = torch.from_numpy(np.ascontiguousarray(s17[..., w])).to(dev)
    return Xtr, Xte, Xsingle


def load_single17(eeg_dir, sub):
    sd = subject_dir(eeg_dir, sub)
    if os.path.exists(f"{sd}/test_single17.npy"):
        return np.load(f"{sd}/test_single17.npy").astype(np.float32)
    return np.load(f"{sd}/test_eeg.npy", mmap_mode="r")[:, :, POSTERIOR_IDX].astype(np.float32)


def load_images(root, keys, cache):
    if os.path.exists(cache):
        return torch.from_numpy(np.load(cache, mmap_mode="r"))
    out = np.zeros((len(keys), 3, 224, 224), np.uint8)
    for i, k in enumerate(keys):
        p = f"{root}/{k}"
        if not os.path.exists(p):
            p = f"{root}/" + k.replace("train_images/", "training_images/", 1)
        im = Image.open(p).convert("RGB")
        w, h = im.size
        s = 224 / min(w, h)
        im = im.resize((max(224, round(w * s)), max(224, round(h * s))), Image.BICUBIC)
        w, h = im.size
        l, t = (w - 224) // 2, (h - 224) // 2
        out[i] = np.asarray(im.crop((l, t, l + 224, t + 224))).transpose(2, 0, 1)
        if i % 2000 == 0:
            log(f"images {i}/{len(keys)}")
    np.save(cache, out)
    return torch.from_numpy(out)
