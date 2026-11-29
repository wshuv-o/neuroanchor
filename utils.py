import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import yaml

ROOT = Path(__file__).resolve().parent

CHANNELS = ['Fp1', 'Fp2', 'AF7', 'AF3', 'AFz', 'AF4', 'AF8', 'F7', 'F5', 'F3', 'F1', 'F2', 'F4', 'F6', 'F8', 'FT9',
            'FT7', 'FC5', 'FC3', 'FC1', 'FCz', 'FC2', 'FC4', 'FC6', 'FT8', 'FT10', 'T7', 'C5', 'C3', 'C1', 'Cz', 'C2',
            'C4', 'C6', 'T8', 'TP9', 'TP7', 'CP5', 'CP3', 'CP1', 'CPz', 'CP2', 'CP4', 'CP6', 'TP8', 'TP10', 'P7',
            'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']
POSTERIOR = ['P7', 'P5', 'P3', 'P1', 'Pz', 'P2', 'P4', 'P6', 'P8', 'PO7', 'PO3', 'POz', 'PO4', 'PO8', 'O1', 'Oz', 'O2']
POSTERIOR_IDX = [CHANNELS.index(c) for c in POSTERIOR]
CLIP_MEAN = torch.tensor((0.48145466, 0.4578275, 0.40821073)).view(1, 3, 1, 1)
CLIP_STD = torch.tensor((0.26862954, 0.26130258, 0.27577711)).view(1, 3, 1, 1)
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"


def log(*a):
    print(time.strftime("%H:%M:%S"), *a, flush=True)


def set_seed(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)


def load_config(path):
    cfg = yaml.safe_load(open(path))
    paths = cfg.setdefault("paths", {})
    env = {"data": "NEUROANCHOR_DATA", "outputs": "NEUROANCHOR_OUT", "generator": "NEUROANCHOR_SD"}
    for k, v in env.items():
        if os.environ.get(v):
            paths[k] = os.environ[v]
    for k, v in list(paths.items()):
        p = Path(v)
        paths[k] = str(p if p.is_absolute() else ROOT / p)
    return cfg


def data_paths(cfg):
    d = Path(cfg["paths"]["data"])
    o = Path(cfg["paths"]["outputs"])
    return dict(eeg=d / "eeg", images=d / "images", outputs=o, galleries=o / "galleries", runs=o / "runs",
                emb=o / "embeddings", recon=o / "recon")


def nrm(x):
    return x / np.linalg.norm(x, axis=-1, keepdims=True)


def concept(key):
    return str(key).split("/")[1]


def two_way(P, Y):
    S = P @ Y.T
    d = np.diag(S)[:, None]
    return float(((S < d).sum(1) / (S.shape[1] - 1)).mean())


def single_trial_index(n_trials, seed=0):
    return int(np.random.RandomState(seed).randint(n_trials))
