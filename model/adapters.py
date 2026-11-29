import os

import torch
import torch.nn as nn
from torch.utils.checkpoint import checkpoint

from utils import CLIP_MEAN, CLIP_STD


def load_vith():
    import open_clip
    from huggingface_hub import hf_hub_download
    m = open_clip.create_model("ViT-H-14", pretrained=None)
    ck = os.environ.get("VITH_CKPT") or hf_hub_download("laion/CLIP-ViT-H-14-laion2B-s32B-b79K", "open_clip_pytorch_model.bin")
    sd = torch.load(ck, map_location="cpu", mmap=True, weights_only=True)
    m.load_state_dict(sd)
    del sd
    return m


class ViTTrunk(nn.Module):
    def __init__(self, layers):
        super().__init__()
        m = load_vith()
        v = m.visual
        self.layers = list(layers)
        self.conv1, self.cls, self.pos, self.ln_pre = v.conv1, v.class_embedding, v.positional_embedding, v.ln_pre
        self.blocks = nn.ModuleList(list(v.transformer.resblocks)[:max(layers)])
        self.batch_first = getattr(v.transformer, "batch_first", True)
        del m

    @torch.no_grad()
    def forward(self, img_u8):
        x = (img_u8.float() / 255 - CLIP_MEAN.to(img_u8.device)) / CLIP_STD.to(img_u8.device)
        x = self.conv1(x.half())
        B, D, H, W = x.shape
        x = x.flatten(2).transpose(1, 2)
        x = torch.cat([self.cls.view(1, 1, -1).expand(B, -1, -1).to(x.dtype), x], 1) + self.pos.to(x.dtype)
        x = self.ln_pre(x)
        if not self.batch_first:
            x = x.transpose(0, 1)
        outs = []
        for i, b in enumerate(self.blocks, 1):
            x = b(x)
            if i in self.layers:
                h = x.transpose(0, 1) if not self.batch_first else x
                outs.append(h[:, 1:].transpose(1, 2).reshape(B, D, H, W))
        return torch.stack(outs, 1)


class LocalAdapter(nn.Module):
    def __init__(self, D=1280, da=256, out=1024, final_gelu=True):
        super().__init__()
        blk = lambda i, o, k, act=True: [nn.Conv2d(i, o, k, padding=k // 2), nn.GroupNorm(32, o)] + ([nn.GELU()] if act else [])
        self.A = nn.Sequential(*blk(D, da, 1), *blk(da, da, 3), *blk(da, D, 1, final_gelu))
        self.q = nn.Linear(D, out)

    def _f(self, X):
        X = X.float()
        return self.q((X + self.A(X)).mean((2, 3)))

    def forward(self, X, chunk=64):
        if not (self.training and torch.is_grad_enabled()):
            return self._f(X)
        return torch.cat([checkpoint(self._f, X[i:i + chunk], use_reentrant=False) for i in range(0, len(X), chunk)])


class MultiDepthImageEncoder(nn.Module):
    def __init__(self, n_layers):
        super().__init__()
        self.ads = nn.ModuleList([LocalAdapter() for _ in range(n_layers)])

    def forward(self, tok):
        return sum(ad(tok[:, i]) for i, ad in enumerate(self.ads))
