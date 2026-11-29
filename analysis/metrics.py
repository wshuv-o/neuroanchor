import argparse
import json
import os
import sys
from pathlib import Path

os.environ.setdefault("KMP_DUPLICATE_LIB_OK", "TRUE")

import numpy as np
import torch
import torch.nn.functional as F
from PIL import Image

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

dev = "cuda" if torch.cuda.is_available() else "cpu"
TWO_WAY = ("AlexNet(2)", "AlexNet(5)", "Inception", "CLIP")


def to_tensor(ims, size):
    return torch.stack([torch.from_numpy(np.asarray(im.convert("RGB").resize((size, size), Image.BICUBIC)).copy())
                        .permute(2, 0, 1).float() / 255 for im in ims])


def two_way(R, G):
    R = R - R.mean(1, keepdim=True)
    G = G - G.mean(1, keepdim=True)
    C = F.normalize(R, dim=1) @ F.normalize(G, dim=1).T
    d = torch.diag(C)[:, None]
    return float(((C < d).sum(1).float() / (C.shape[1] - 1)).mean())


def corr_dist(fr, fg):
    fr = fr - fr.mean(1, keepdim=True)
    fg = fg - fg.mean(1, keepdim=True)
    return float((1 - (F.normalize(fr, dim=1) * F.normalize(fg, dim=1)).sum(1)).mean())


@torch.no_grad()
def feats(model, X, pre, bs=25):
    return torch.cat([model(pre(X[i:i + bs]).to(dev)).flatten(1).float().cpu() for i in range(0, len(X), bs)])


@torch.no_grad()
def compute(rec, gt, full=True):
    import torchvision.transforms as TV
    from skimage.color import rgb2gray
    from skimage.metrics import structural_similarity as ssim
    from torchvision.models import AlexNet_Weights, Inception_V3_Weights, alexnet, inception_v3
    from torchvision.models.feature_extraction import create_feature_extractor
    res = dict(n=len(rec))
    R, G = to_tensor(rec, 425), to_tensor(gt, 425)
    res["PixCorr"] = float(np.mean([np.corrcoef(R[i].flatten().numpy(), G[i].flatten().numpy())[0, 1] for i in range(len(R))]))
    res["SSIM"] = float(np.mean([ssim(rgb2gray(G[i].permute(1, 2, 0).numpy()), rgb2gray(R[i].permute(1, 2, 0).numpy()),
                                      gaussian_weights=True, sigma=1.5, use_sample_covariance=False, data_range=1.0)
                                 for i in range(len(R))]))
    norm = TV.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225])
    R, G = to_tensor(rec, 256), to_tensor(gt, 256)
    alex = alexnet(weights=AlexNet_Weights.IMAGENET1K_V1).eval().to(dev)
    for name, layer in (("AlexNet(2)", "features.4"), ("AlexNet(5)", "features.11")):
        m = create_feature_extractor(alex, return_nodes=[layer]).to(dev)
        f = lambda x, m=m, layer=layer: m(x)[layer]
        pre = lambda x: norm(TV.CenterCrop(224)(F.interpolate(x, 256, mode="bilinear", align_corners=False)))
        res[name] = two_way(feats(f, R, pre), feats(f, G, pre))
    inc = create_feature_extractor(inception_v3(weights=Inception_V3_Weights.DEFAULT).eval(), return_nodes=["avgpool"]).to(dev)
    pre = lambda x: norm(TV.CenterCrop(299)(F.interpolate(x, 342, mode="bilinear", align_corners=False)))
    res["Inception"] = two_way(feats(lambda x: inc(x)["avgpool"], R, pre), feats(lambda x: inc(x)["avgpool"], G, pre))
    import open_clip
    clip, _, _ = open_clip.create_model_and_transforms("ViT-L-14", pretrained="openai")
    clip = clip.eval().to(dev)
    cn = TV.Normalize(mean=[0.48145466, 0.4578275, 0.40821073], std=[0.26862954, 0.26130258, 0.27577711])
    pre = lambda x: cn(F.interpolate(x, 224, mode="bicubic", align_corners=False))
    res["CLIP"] = two_way(feats(clip.encode_image, R, pre), feats(clip.encode_image, G, pre))
    if not full:
        res["score"] = float(np.mean([res[k] for k in TWO_WAY]))
        return res
    from torchvision.models import EfficientNet_B1_Weights, efficientnet_b1
    eff = create_feature_extractor(efficientnet_b1(weights=EfficientNet_B1_Weights.DEFAULT).eval(), return_nodes=["avgpool"]).to(dev)
    pre = lambda x: norm(F.interpolate(x, 255, mode="bilinear", align_corners=False))
    res["EffNet-B"] = corr_dist(feats(lambda x: eff(x)["avgpool"], R, pre), feats(lambda x: eff(x)["avgpool"], G, pre))
    swav = torch.hub.load("facebookresearch/swav:main", "resnet50")
    swav = create_feature_extractor(swav.eval(), return_nodes=["avgpool"]).to(dev)
    pre = lambda x: norm(F.interpolate(x, 224, mode="bilinear", align_corners=False))
    res["SwAV"] = corr_dist(feats(lambda x: swav(x)["avgpool"], R, pre), feats(lambda x: swav(x)["avgpool"], G, pre))
    return res


def ground_truth_paths(gt, idx):
    gdirs = sorted(os.listdir(gt))
    out = []
    for i in idx:
        d = os.path.join(gt, gdirs[i])
        out.append(os.path.join(d, sorted(os.listdir(d))[0]))
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--dir", required=True)
    ap.add_argument("--gt", required=True)
    ap.add_argument("--n", type=int, default=200)
    ap.add_argument("--out", default=None)
    ap.add_argument("--no_swav_effnet", action="store_true")
    a = ap.parse_args()
    fs = sorted(x for x in os.listdir(a.dir) if x.endswith(".png") and int(x[:3]) < a.n)
    idx = [int(x[:3]) for x in fs]
    rec = [Image.open(os.path.join(a.dir, x)) for x in fs]
    gt = [Image.open(p) for p in ground_truth_paths(a.gt, idx)]
    res = compute(rec, gt, full=not a.no_swav_effnet)
    print(json.dumps(res))
    json.dump(res, open(a.out or os.path.join(a.dir, f"metrics_n{a.n}.json"), "w"), indent=1)


if __name__ == "__main__":
    main()
