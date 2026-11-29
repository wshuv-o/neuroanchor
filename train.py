import argparse
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from data import image_keys, load_images, load_subject
from model import MultiDepthImageEncoder, ViTTrunk, build_eeg_encoder
from utils import data_paths, load_config, log


def train_seed(seed, a, cfg, P, D):
    tc = cfg["train"]
    Xtr, Xte, Xsingle, Itr, Tte, ktr, kte, tokens, dev = D
    f = f"{P['runs']}/{a.tag}_sub{a.sub:02d}_s{seed}.json"
    if os.path.exists(f):
        return json.load(open(f))
    torch.manual_seed(seed)
    np.random.seed(seed)
    n, T = Xtr.shape[0], Xtr.shape[-1]
    perm = np.random.RandomState(1000 + seed).permutation(n)
    nv = int(round(tc["val_frac"] * n))
    va, tr = torch.as_tensor(np.sort(perm[:nv])), torch.as_tensor(perm[nv:])
    Tva = tokens(va, Itr)
    eeg = build_eeg_encoder(cfg["streams"][a.stream], Xtr.shape[1], T, 1024, tc["dropout"]).to(dev)
    eeg_params = eeg.trainable()
    ad = MultiDepthImageEncoder(len(a.layers)).to(dev)
    g = nn.Parameter(torch.tensor(float(np.log(1 / 0.07)), device=dev))
    params = eeg_params + list(ad.parameters()) + [g]
    opt = torch.optim.AdamW(params, lr=tc["lr"], betas=tuple(tc["betas"]), weight_decay=tc["weight_decay"])
    steps_ep = len(tr) // tc["batch"]
    total = steps_ep * tc["epochs"]
    sched = torch.optim.lr_scheduler.LambdaLR(
        opt, lambda s: min(1.0, (s + 1) / steps_ep) * 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))

    def img_emb(tok):
        with torch.no_grad():
            return F.normalize(torch.cat([ad(tok[i:i + 128]) for i in range(0, len(tok), 128)]), dim=1)

    def score(xe, tok):
        eeg.eval()
        ad.eval()
        with torch.no_grad():
            S = F.normalize(eeg(xe), dim=1) @ img_emb(tok).T
            lab = torch.arange(len(xe), device=dev)
            top = S.topk(5, 1).indices
            r = float((top[:, 0] == lab).float().mean()), float((top == lab[:, None]).any(1).float().mean())
        eeg.train()
        ad.train()
        return r

    best, hist, t0, best_state = None, [], time.time(), None
    for ep in range(1, tc["epochs"] + 1):
        p = tr[torch.randperm(len(tr))]
        tl = 0.0
        for i in range(steps_ep):
            ib = p[i * tc["batch"]:(i + 1) * tc["batch"]]
            ibd = ib.to(dev)
            tok = tokens(ib, Itr)
            ze = F.normalize(eeg(Xtr[ibd].float()), dim=1)
            zi = F.normalize(ad(tok), dim=1)
            lg = g.exp() * ze @ zi.T
            lbl = torch.arange(len(ib), device=dev)
            loss = (F.cross_entropy(lg, lbl) + F.cross_entropy(lg.T, lbl)) / 2
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, tc["grad_clip"])
            opt.step()
            sched.step()
            tl += loss.item()
        v1, v5 = score(Xtr[va.to(dev)].float(), Tva)
        v1_200, _ = score(Xtr[va[:200].to(dev)].float(), Tva[:200])
        t1, t5 = score(Xte, Tte)
        hist.append(dict(ep=ep, loss=tl / steps_ep, val_top1=v1, val_top5=v5, val200_top1=v1_200, top1=t1, top5=t5))
        log(f"ep {ep:2d} loss {tl / steps_ep:.3f} val {100 * v1:.1f}/{100 * v5:.1f} (200-way {100 * v1_200:.1f}) "
            f"| test {100 * t1:.1f}/{100 * t5:.1f} ({time.time() - t0:.0f}s)")
        if best is None or v1 > best["val_top1"]:
            best = dict(hist[-1])
            if a.gallery:
                best_state = ({k: v.detach().clone() for k, v in eeg.state_dict().items()},
                              {k: v.detach().clone() for k, v in ad.state_dict().items()})
            eeg.eval()
            ad.eval()
            with torch.no_grad():
                emb = img_emb(Tte)
                lab = torch.arange(len(kte), device=dev)
                R = Xsingle.shape[1]
                best["single_top1"] = float(np.mean([(F.normalize(eeg(Xsingle[:, r].float()), dim=1) @ emb.T)
                                                     .argmax(1).eq(lab).float().mean().item() for r in range(R)]))
                gen = torch.Generator().manual_seed(0)
                curve = {}
                for k in [k for k in (1, 2, 4, 8, 16, 32, 40, 80) if k <= R]:
                    accs = []
                    for _ in range(1 if k == R else 10):
                        idx = torch.randperm(R, generator=gen)[:k].to(Xsingle.device)
                        ze_n = F.normalize(eeg(Xsingle[:, idx].float().mean(1)), dim=1)
                        accs.append((ze_n @ emb.T).argmax(1).eq(lab).float().mean().item())
                    curve[str(k)] = [float(np.mean(accs)), float(np.std(accs))]
                best["n_curve"] = curve
                if a.save_emb:
                    os.makedirs(P["emb"], exist_ok=True)
                    zs = torch.stack([F.normalize(eeg(Xsingle[:, r].float()), dim=1) for r in range(R)], 1)
                    np.savez_compressed(f"{P['emb']}/{a.tag}_sub{a.sub:02d}_s{seed}.npz", eeg=zs.half().cpu().numpy(),
                                        img=emb.half().cpu().numpy(), ep=best["ep"])
            eeg.train()
            ad.train()
    if a.gallery:
        eeg.load_state_dict(best_state[0])
        ad.load_state_dict(best_state[1])
        eeg.eval()
        ad.eval()
        N = Xtr.shape[0]
        with torch.no_grad():
            gi = [img_emb(tokens(torch.arange(i, min(N, i + 256)), Itr)).half().cpu() for i in range(0, N, 256)]
            ge = torch.cat([F.normalize(eeg(Xtr[i:i + 1024].float()), dim=1).half().cpu() for i in range(0, N, 1024)])
            ta = F.normalize(eeg(Xte), dim=1).half().cpu()
            ts = torch.stack([F.normalize(eeg(Xsingle[:, r].float()), dim=1) for r in range(Xsingle.shape[1])], 1).half().cpu()
        os.makedirs(P["galleries"], exist_ok=True)
        np.savez(f"{P['galleries']}/{a.tag}_sub{a.sub:02d}_s{seed}.npz", img_tr=torch.cat(gi).numpy(), eeg_tr=ge.numpy(),
                 eeg_te_avg=ta.numpy(), eeg_te_single=ts.numpy(), img_te=img_emb(Tte).half().cpu().numpy(),
                 val=va.numpy(), ep=best["ep"], keys_tr=np.array(ktr), keys_te=np.array(kte))
        log(f"saved training gallery ({N} images)")
    r = dict(best=best, last=hist[-1], hist=hist, secs=time.time() - t0,
             args=dict(sub=a.sub, stream=a.stream, layers=a.layers, seed=seed, **{k: v for k, v in tc.items() if k != "seeds"}))
    json.dump(r, open(f, "w"))
    log(f"sub-{a.sub:02d} {a.tag} seed {seed}: best-val epoch {best['ep']} VAL {100 * best['val_top1']:.1f} | "
        f"test top1 {100 * best['top1']:.1f} top5 {100 * best['top5']:.1f} single {100 * best['single_top1']:.2f}")
    return r


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--config", default="config/train.yaml")
    ap.add_argument("--sub", type=int, required=True)
    ap.add_argument("--stream", default="proj", choices=["proj", "atm", "nice"])
    ap.add_argument("--seeds", default=None)
    ap.add_argument("--layers", default=None)
    ap.add_argument("--tag", default=None)
    ap.add_argument("--gallery", action="store_true")
    ap.add_argument("--save_emb", action="store_true")
    a = ap.parse_args()
    cfg = load_config(a.config)
    P = data_paths(cfg)
    os.makedirs(P["runs"], exist_ok=True)
    a.layers = [int(x) for x in a.layers.split(",")] if a.layers else list(cfg["image"]["layers"])
    seeds = [int(x) for x in a.seeds.split(",")] if a.seeds else list(cfg["train"]["seeds"])
    a.tag = a.tag or a.stream
    dev = "cuda"
    Xtr, Xte, Xsingle = load_subject(str(P["eeg"]), a.sub, cfg["eeg"]["window"], dev)
    ktr, kte = image_keys(str(P["eeg"]), a.sub)
    Itr = load_images(str(P["images"]), ktr, f"{P['images']}/train_u8.npy")
    Ite = load_images(str(P["images"]), kte, f"{P['images']}/test_u8.npy")
    trunk = ViTTrunk(a.layers).half().to(dev).eval()
    for p in trunk.parameters():
        p.requires_grad_(False)
    chunk = cfg["image"]["vit_chunk"]

    def tokens(idx_cpu, src):
        return torch.cat([trunk(src[idx_cpu[i:i + chunk]].to(dev, non_blocking=True)) for i in range(0, len(idx_cpu), chunk)])

    log(f"sub-{a.sub:02d}: train {tuple(Xtr.shape)} test {tuple(Xte.shape)}; stream {a.stream}, ViT layers {a.layers}")
    Tte = tokens(torch.arange(len(kte)), Ite)
    D = (Xtr, Xte, Xsingle, Itr, Tte, ktr, kte, tokens, dev)
    res = {s: train_seed(s, a, cfg, P, D) for s in seeds}
    m = lambda k: 100 * np.mean([r["best"][k] for r in res.values()])
    log(f"MEAN sub-{a.sub:02d} {a.tag}: VAL {m('val_top1'):.2f} | test top1 {m('top1'):.2f} top5 {m('top5'):.2f} "
        f"single {m('single_top1'):.2f}")


if __name__ == "__main__":
    main()
