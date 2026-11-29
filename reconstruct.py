import argparse
import json
import os
import time

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image, ImageFilter

from utils import concept, data_paths, load_config, log, nrm, single_trial_index, two_way


def load_streams(gallery, tags, sub, seed):
    gs = [np.load(f"{gallery}/{t}_sub{sub:02d}_s{seed}.npz") for t in tags]
    keys = [str(x) for x in gs[0]["keys_tr"]]
    for g in gs[1:]:
        assert np.array_equal(np.sort(g["val"]), np.sort(gs[0]["val"])), "streams must share the validation split"
        assert [str(x) for x in g["keys_tr"]] == keys, "streams must share the training image order"
    return gs, [nrm(g["img_tr"].astype(np.float32)) for g in gs], keys


def fused_similarity(gs, Gs, field, idx=None, r=None):
    out = 0
    for g, G in zip(gs, Gs):
        if field == "train":
            Z = nrm(g["eeg_tr"].astype(np.float32))[idx]
        elif field == "avg":
            Z = nrm(g["eeg_te_avg"].astype(np.float32))
        else:
            Z = nrm(g["eeg_te_single"][:, r].astype(np.float32))
        out = out + Z @ G.T
    return out


def topk(S, k, T):
    idx = np.argpartition(-S, k - 1, axis=1)[:, :k] if k < S.shape[1] else np.argsort(-S, 1)
    s = np.take_along_axis(S, idx, 1)
    w = np.exp((s - s.max(1, keepdims=True)) / T)
    return idx, w / w.sum(1, keepdims=True)


def anchors(S, C, k, T, exclude=None):
    if exclude is not None:
        S = np.where(exclude, -np.inf, S)
    idx, w = topk(S, k, T)
    return nrm(np.einsum("mk,mkd->md", w, C[idx])), idx, w


def blend(U8, idx, w, radius):
    x = np.einsum("k,kchw->hwc", w, U8[np.sort(idx)][np.argsort(np.argsort(idx))].astype(np.float32))
    im = Image.fromarray(np.clip(x, 0, 255).astype(np.uint8))
    return im.filter(ImageFilter.GaussianBlur(radius)) if radius > 0 else im


def fit(a, cfg, P):
    rc = cfg["retrieval"]
    gs, Gs, keys = load_streams(a.gallery, a.tags, a.sub, rc["seed"])
    Ctr = np.load(f"{a.img}/clip_vith_train.npy").astype(np.float32)
    Cte = np.load(f"{a.img}/clip_vith_test.npy").astype(np.float32)
    assert len(Ctr) == len(Gs[0])
    norm = float(np.linalg.norm(Ctr, axis=1).mean())
    Cn, Cten = nrm(Ctr), nrm(Cte)
    val = gs[0]["val"]
    con = np.array([concept(k) for k in keys])
    excl = con[val][:, None] == con[None, :]
    Sval = fused_similarity(gs, Gs, "train", val)
    grid = []
    for k in rc["k_grid"]:
        for T in [t * len(gs) for t in rc["T_grid"]]:
            Pv = anchors(Sval, Cn, k, T, excl)[0]
            grid.append(dict(k=k, T=T, val_two_way=two_way(Pv, Cn[val]), val_cos=float((Pv * Cn[val]).sum(1).mean())))
    best = max(grid, key=lambda r: r["val_two_way"])
    k, T = best["k"], best["T"]
    assert not {concept(x) for x in gs[0]["keys_te"]} & set(con), "test concepts found in the training gallery"
    A, ia, wa = anchors(fused_similarity(gs, Gs, "avg"), Cn, k, T)
    R = gs[0]["eeg_te_single"].shape[1]
    single = [anchors(fused_similarity(gs, Gs, "single", r=r), Cn, k, T) for r in range(R)]
    S1 = np.stack([s[0] for s in single], 1)
    r0 = single_trial_index(R, rc["single_trial_seed"])
    floor = nrm(Ctr.mean(0))
    res = dict(sub=a.sub, k=k, T=T, val=best, grid=grid,
               test_two_way_avg=two_way(A, Cten),
               test_two_way_single=float(np.mean([two_way(S1[:, r], Cten) for r in range(R)])),
               test_cos_avg=float((A * Cten).sum(1).mean()),
               test_cos_single=float((S1 * Cten[:, None]).sum(-1).mean()),
               floor_cos=float((Cten @ floor).mean()))
    os.makedirs(a.out, exist_ok=True)
    np.savez(f"{a.out}/pred_{a.name}_sub{a.sub:02d}.npz", avg=A, single=S1, norm=norm, k=k, T=T, single_r=r0,
             idx_avg=ia, w_avg=wa, idx_single=single[r0][1], w_single=single[r0][2])
    json.dump(res, open(f"{a.out}/fit_{a.name}_sub{a.sub:02d}.json", "w"), indent=1)
    log(f"sub-{a.sub:02d}: k {k} T {T} | val two-way {100 * best['val_two_way']:.1f} | test embedding two-way "
        f"avg {100 * res['test_two_way_avg']:.1f} single {100 * res['test_two_way_single']:.1f} | "
        f"cos avg {res['test_cos_avg']:.3f} single {res['test_cos_single']:.3f} (mean-image {res['floor_cos']:.3f})")


def make_pipe(sd, ddim=True, slicing=False):
    from diffusers import DDIMScheduler, StableUnCLIPImg2ImgPipeline

    class Truncated(DDIMScheduler):
        keep = None

        def set_timesteps(self, n, device=None):
            super().set_timesteps(n, device=device)
            if self.keep is not None:
                self.timesteps = self.timesteps[len(self.timesteps) - self.keep:]

    pipe = StableUnCLIPImg2ImgPipeline.from_pretrained(sd, torch_dtype=torch.float16, variant="fp16", use_safetensors=True)
    if ddim:
        pipe.scheduler = Truncated.from_config(pipe.scheduler.config)
    for n in ("unet", "vae", "text_encoder", "image_normalizer"):
        getattr(pipe, n).to("cuda")
    pipe.set_progress_bar_config(disable=True)
    if slicing:
        pipe.enable_attention_slicing()
    return pipe


@torch.no_grad()
def generate_one(pipe, emb, init, strength, seed, steps, guidance, res):
    dev = "cuda"
    g = torch.Generator(dev).manual_seed(seed)
    sch = pipe.scheduler
    trunc = hasattr(sch, "keep")
    if strength >= 1.0 or init is None or not trunc:
        if trunc:
            sch.keep = None
        return pipe(image_embeds=emb, prompt="", noise_level=0, num_inference_steps=steps, guidance_scale=guidance,
                    height=res, width=res, generator=g).images[0]
    keep = max(1, int(round(steps * strength)))
    sch.keep = None
    sch.set_timesteps(steps, device=dev)
    t0 = sch.timesteps[steps - keep]
    x = torch.from_numpy(np.asarray(init.resize((res, res), Image.BICUBIC)).copy()).permute(2, 0, 1)[None]
    x = x.to(dev, torch.float16) / 127.5 - 1
    z0 = pipe.vae.encode(x).latent_dist.mean * pipe.vae.config.scaling_factor
    noise = torch.randn(z0.shape, generator=g, device=dev, dtype=z0.dtype)
    lat = sch.add_noise(z0, noise, t0[None])
    sch.keep = keep
    out = pipe(image_embeds=emb, prompt="", noise_level=0, num_inference_steps=steps, guidance_scale=guidance,
               height=res, width=res, latents=lat, generator=g).images[0]
    sch.keep = None
    return out


def gen_settings(a, cfg):
    gc = cfg["generation"]
    s = a.strength if a.strength is not None else gc["strength"]
    gd = a.guidance if a.guidance is not None else gc["guidance"]
    return s, gd, gc["steps"], gc["resolution"], gc["blur"]


def generate(a, cfg, P):
    strength, guidance, steps, res, radius = gen_settings(a, cfg)
    if a.package:
        m = json.load(open(f"{a.package}/meta.json"))
        sub, tag = m["sub"], m["tag"]
        sources = {k: (np.load(f"{a.package}/{k}/anchors.npy"), None, None) for k in a.kinds}
        get_init = lambda kind, i: Image.open(f"{a.package}/{kind}/blend_{i:03d}.png").convert("RGB")
        strength = m["strength"]
    else:
        sub = a.sub
        Pz = np.load(f"{a.out}/pred_{a.name}_sub{sub:02d}.npz")
        norm = float(Pz["norm"])
        r0 = int(Pz["single_r"])
        has = "idx_avg" in Pz.files
        sources = {"avg": (Pz["avg"] * norm, Pz["idx_avg"] if has else None, Pz["w_avg"] if has else None),
                   "single": (Pz["single"][:, r0] * norm, Pz["idx_single"] if has else None, Pz["w_single"] if has else None)}
        assert has or strength >= 1, "this prediction file has no retrieval indices: use --strength 1"
        U8 = np.load(f"{a.img}/train_u8.npy", mmap_mode="r") if strength < 1 else None
        get_init = lambda kind, i: blend(U8, sources[kind][1][i], sources[kind][2][i], radius) if U8 is not None else None
        tag = f"{a.name}_s{int(round(100 * strength))}"
    pipe = make_pipe(a.sd, ddim=strength < 1, slicing=a.slice)
    for kind in a.kinds:
        Z = sources[kind][0]
        d = f"{a.out}/img_{tag}_sub{sub:02d}/{kind}"
        os.makedirs(d, exist_ok=True)
        t0 = time.time()
        for i in range(min(a.n, len(Z))):
            f = f"{d}/{i:03d}.png"
            if os.path.exists(f):
                continue
            e = torch.from_numpy(np.asarray(Z[i:i + 1], np.float32)).to("cuda", torch.float16)
            generate_one(pipe, e, get_init(kind, i), strength, i, steps, guidance, res).save(f)
            if i % 20 == 0:
                log(f"{kind} {i} ({time.time() - t0:.0f}s)")


def package(a, cfg, P):
    strength, guidance, steps, res, radius = gen_settings(a, cfg)
    Pz = np.load(f"{a.out}/pred_{a.name}_sub{a.sub:02d}.npz")
    norm = float(Pz["norm"])
    r0 = int(Pz["single_r"])
    U8 = np.load(f"{a.img}/train_u8.npy", mmap_mode="r")
    d = f"{a.out}/package_{a.name}_sub{a.sub:02d}"
    for kind, Z, idx, w in (("avg", Pz["avg"], Pz["idx_avg"], Pz["w_avg"]),
                            ("single", Pz["single"][:, r0], Pz["idx_single"], Pz["w_single"])):
        os.makedirs(f"{d}/{kind}", exist_ok=True)
        np.save(f"{d}/{kind}/anchors.npy", (Z * norm).astype(np.float32))
        for i in range(len(Z)):
            blend(U8, idx[i], w[i], radius).save(f"{d}/{kind}/blend_{i:03d}.png")
    json.dump(dict(sub=a.sub, single_trial=r0, strength=strength, guidance=guidance, steps=steps, res=res, blur=radius,
                   tag=f"{a.name}_s{int(round(100 * strength))}"), open(f"{d}/meta.json", "w"), indent=1)
    log(f"package written: {d}")


def control(a, cfg, P):
    strength, guidance, steps, res, radius = gen_settings(a, cfg)
    Pz = np.load(f"{a.out}/pred_{a.name}_sub{a.sub:02d}.npz")
    norm = float(Pz["norm"])
    A, idx, w = Pz["avg"] * norm, Pz["idx_avg"], Pz["w_avg"]
    rs = np.random.RandomState(0)
    while True:
        perm = rs.permutation(len(A))
        if not (perm == np.arange(len(A))).any():
            break
    U8 = np.load(f"{a.img}/train_u8.npy", mmap_mode="r")
    d = f"{a.out}/img_{a.name}_s{int(round(100 * strength))}_shufblend_sub{a.sub:02d}/avg"
    os.makedirs(d, exist_ok=True)
    np.save(f"{d}/../perm.npy", perm)
    pipe = make_pipe(a.sd, ddim=True, slicing=a.slice)
    for i in range(min(a.n, len(A))):
        f = f"{d}/{i:03d}.png"
        if os.path.exists(f):
            continue
        e = torch.from_numpy(np.asarray(A[i:i + 1], np.float32)).to("cuda", torch.float16)
        init = blend(U8, idx[perm[i]], w[perm[i]], radius)
        generate_one(pipe, e, init, strength, i, steps, guidance, res).save(f)
        if i % 20 == 0:
            log(f"control {i}")


def validation_set(a, cfg):
    vc, rc = cfg["validation"], cfg["retrieval"]
    gs, Gs, keys = load_streams(a.gallery, a.tags, a.sub, rc["seed"])
    fitres = json.load(open(f"{a.out}/fit_{a.name}_sub{a.sub:02d}.json"))
    k, T = fitres["k"], fitres["T"]
    val_all = np.sort(gs[0]["val"])
    val = val_all[np.linspace(0, len(val_all) - 1, vc["n_images"]).astype(int)]
    Ctr = np.load(f"{a.img}/clip_vith_train.npy").astype(np.float32)
    con = np.array([concept(x) for x in keys])
    S = fused_similarity(gs, Gs, "train", val)
    A, idx, w = anchors(S, nrm(Ctr), k, T, con[val][:, None] == con[None, :])
    gt = [Image.open(os.path.join(a.img, keys[i].replace("train_images/", "training_images/"))).convert("RGB") for i in val]
    return A, idx, w, gt, float(np.linalg.norm(Ctr, axis=1).mean()), k, T


@torch.no_grad()
def clip_two_way_cpu(ims, gt):
    import open_clip
    import torchvision.transforms as TV
    from analysis.metrics import two_way as tw
    clip, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    clip = clip.eval()
    cn = TV.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
    emb = lambda L: clip.encode_image(cn(torch.stack([torch.from_numpy(np.asarray(im.convert("RGB").resize(
        (224, 224), Image.BICUBIC)).copy()).permute(2, 0, 1).float() / 255 for im in L]))).float()
    return tw(emb(ims), emb(gt))


def validate(a, cfg, P):
    vc, gc = cfg["validation"], cfg["generation"]
    A, idx, w, gt, norm, k, T = validation_set(a, cfg)
    out = f"{a.out}/validation_sub{a.sub:02d}"
    res = dict(sub=a.sub, k=k, T=T, n=len(A), what=a.what)
    if a.what == "guidance":
        pipe = make_pipe(a.sd, ddim=False, slicing=a.slice)
        res["guidance"] = {}
        for gd in vc["guidance_grid"]:
            d = f"{out}/guidance{gd:g}"
            os.makedirs(d, exist_ok=True)
            ims = []
            for j in range(len(A)):
                f = f"{d}/{j:03d}.png"
                if not os.path.exists(f):
                    e = torch.from_numpy(A[j:j + 1] * norm).to("cuda", torch.float16)
                    generate_one(pipe, e, None, 1.0, j, gc["steps"], gd, gc["resolution"]).save(f)
                ims.append(Image.open(f))
            res["guidance"][f"{gd:g}"] = clip_two_way_cpu(ims, gt)
            log(f"guidance {gd:g}: validation CLIP two-way {100 * res['guidance'][f'{gd:g}']:.1f}%")
    else:
        from analysis.metrics import compute
        U8 = np.load(f"{a.img}/train_u8.npy", mmap_mode="r")
        pipe = make_pipe(a.sd, ddim=True, slicing=a.slice)
        ims = {}
        for s in vc["strength_grid"]:
            d = f"{out}/strength{int(round(100 * s))}"
            os.makedirs(d, exist_ok=True)
            ims[s] = []
            for j in range(len(A)):
                f = f"{d}/{j:03d}.png"
                if not os.path.exists(f):
                    e = torch.from_numpy(A[j:j + 1] * norm).to("cuda", torch.float16)
                    generate_one(pipe, e, blend(U8, idx[j], w[j], gc["blur"]), s, j, gc["steps"], gc["guidance"],
                                 gc["resolution"]).save(f)
                ims[s].append(Image.open(f).convert("RGB"))
        del pipe
        torch.cuda.empty_cache()
        res["blend_only"] = compute([blend(U8, idx[j], w[j], gc["blur"]) for j in range(len(A))], gt, full=False)
        res["strength"] = {f"{s:g}": compute(L, gt, full=False) for s, L in ims.items()}
        res["chosen"] = max(res["strength"], key=lambda s: res["strength"][s]["score"])
        log(f"chosen strength {res['chosen']}")
    json.dump(res, open(f"{out}/{a.what}.json", "w"), indent=1)


def regress(a, cfg, P):
    from data import image_keys, load_subject
    from model import ChannelAttentionEEG
    dev = "cuda"
    Xtr, _, S = load_subject(str(P["eeg"]), a.sub, (0, 175), dev)
    Ctr = np.load(f"{a.img}/clip_vith_train.npy")
    Cte = np.load(f"{a.img}/clip_vith_test.npy")
    norm = float(np.linalg.norm(Ctr, axis=1).mean())
    center = Ctr.mean(0) if a.center else np.zeros(Ctr.shape[1], np.float32)
    Ytr = F.normalize(torch.from_numpy(Ctr - center).to(dev), dim=1)
    Yte = F.normalize(torch.from_numpy(Cte - center).to(dev), dim=1)
    Ctr_n = F.normalize(torch.from_numpy(Ctr).to(dev), dim=1)
    Cte_n = F.normalize(torch.from_numpy(Cte).to(dev), dim=1)
    ctr_t = torch.from_numpy(center).to(dev)
    full = lambda z, al: F.normalize(ctr_t + al * z, dim=1) if a.center else z
    alphas = [float(x) for x in np.linspace(0, 40, 81)] if a.center else [1.0]
    n, T = Xtr.shape[0], Xtr.shape[-1]
    torch.manual_seed(0)
    perm = np.random.RandomState(1000).permutation(n)
    nv = int(round(0.03 * n))
    va, tr = torch.as_tensor(np.sort(perm[:nv])).to(dev), torch.as_tensor(perm[nv:]).to(dev)
    enc = ChannelAttentionEEG(17, T, 1024, 0.5).to(dev)
    g = torch.nn.Parameter(torch.tensor(float(np.log(1 / 0.07)), device=dev))
    params = list(enc.parameters()) + [g]
    opt = torch.optim.AdamW(params, lr=a.lr, weight_decay=0.05)
    steps = len(tr) // a.bs
    total = steps * a.epochs
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: 0.5 * (1 + np.cos(np.pi * min(1.0, s / total))))

    def predict(x):
        enc.eval()
        with torch.no_grad():
            z = torch.cat([F.normalize(enc(x[i:i + 1024]), dim=1) for i in range(0, len(x), 1024)])
        enc.train()
        return z

    def top1(z, Y):
        return float((z @ Y.T).argmax(1).eq(torch.arange(len(z), device=dev)).float().mean())

    best = None
    for ep in range(1, a.epochs + 1):
        p = tr[torch.randperm(len(tr), device=dev)]
        for i in range(steps):
            ib = p[i * a.bs:(i + 1) * a.bs]
            z = F.normalize(enc(Xtr[ib]), dim=1)
            y = Ytr[ib]
            lg = g.exp() * z @ y.T
            lab = torch.arange(len(ib), device=dev)
            loss = (F.cross_entropy(lg, lab) + F.cross_entropy(lg.T, lab)) / 2 + a.mse * F.mse_loss(z, y) * 1024
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
        zv = predict(Xtr[va])
        v = top1(zv, Ytr[va])
        za = predict(S.float().mean(1))
        log(f"ep {ep:2d} val top1 {100 * v:.1f} | test 80-avg top1 {100 * top1(za, Yte):.1f}")
        if best is None or v > best["val_top1"]:
            vc = [float((full(zv, al) * Ctr_n[va]).sum(1).mean()) for al in alphas]
            al = alphas[int(np.argmax(vc))]
            zs = torch.stack([predict(S[:, r].float()) for r in range(S.shape[1])], 1)
            fa, fs = full(za, al), full(zs.reshape(-1, zs.shape[-1]), al).reshape(zs.shape)
            best = dict(ep=ep, val_top1=v, alpha=al, test_cos_avg=float((fa * Cte_n).sum(1).mean()))
            np.savez_compressed(f"{a.out}/pred_{a.name}_sub{a.sub:02d}.npz", avg=fa.cpu().numpy(),
                                single=fs.half().cpu().numpy(), norm=norm, single_r=single_trial_index(S.shape[1]))
    json.dump(best, open(f"{a.out}/fit_{a.name}_sub{a.sub:02d}.json", "w"), indent=1)
    log(f"regression baseline: {best}")


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("step", choices=["fit", "validate", "generate", "package", "control", "regress"])
    ap.add_argument("--config", default="config/reconstruct.yaml")
    ap.add_argument("--sub", type=int, default=8)
    ap.add_argument("--tags", default=None)
    ap.add_argument("--name", default="anchor")
    ap.add_argument("--gallery", default=None)
    ap.add_argument("--img", default=None)
    ap.add_argument("--out", default=None)
    ap.add_argument("--sd", default=None)
    ap.add_argument("--what", default="strength", choices=["guidance", "strength"])
    ap.add_argument("--strength", type=float, default=None)
    ap.add_argument("--guidance", type=float, default=None)
    ap.add_argument("--kinds", default="avg,single")
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--package", default=None)
    ap.add_argument("--slice", action="store_true")
    ap.add_argument("--center", action="store_true")
    ap.add_argument("--mse", type=float, default=1.0)
    ap.add_argument("--epochs", type=int, default=40)
    ap.add_argument("--lr", type=float, default=3e-4)
    ap.add_argument("--bs", type=int, default=1024)
    a = ap.parse_args()
    cfg = load_config(a.config)
    P = data_paths(cfg)
    a.tags = a.tags.split(",") if a.tags else list(cfg["retrieval"]["streams"])
    a.gallery = a.gallery or str(P["galleries"])
    a.img = a.img or str(P["images"])
    a.out = a.out or str(P["recon"])
    a.sd = a.sd or cfg["paths"]["generator"]
    a.kinds = a.kinds.split(",")
    os.makedirs(a.out, exist_ok=True)
    dict(fit=fit, validate=validate, generate=generate, package=package, control=control, regress=regress)[a.step](a, cfg, P)


if __name__ == "__main__":
    main()
