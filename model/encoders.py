import numpy as np
import torch
import torch.nn as nn


class ResidualAdd(nn.Module):
    def __init__(self, fn):
        super().__init__()
        self.fn = fn

    def forward(self, x):
        return x + self.fn(x)


class ProjectionEEG(nn.Module):
    def __init__(self, z_dim=1024, c_num=17, T=250, drop_proj=0.3):
        super().__init__()
        self.input_dim = c_num * T
        self.model = nn.Sequential(nn.Linear(self.input_dim, z_dim),
                                   ResidualAdd(nn.Sequential(nn.GELU(), nn.Linear(z_dim, z_dim), nn.Dropout(drop_proj))),
                                   nn.LayerNorm(z_dim))
        self.logit_scale = nn.Parameter(torch.ones([]) * np.log(1 / 0.07))
        self.softplus = nn.Softplus()

    def forward(self, x):
        return self.model(x.reshape(x.shape[0], self.input_dim))

    def trainable(self):
        return list(self.model.parameters())


class TSConv(nn.Module):
    def __init__(self, C, drop=0.5):
        super().__init__()
        self.net = nn.Sequential(nn.Conv2d(1, 40, (1, 25)), nn.AvgPool2d((1, 51), (1, 5)), nn.BatchNorm2d(40), nn.ELU(),
                                 nn.Conv2d(40, 40, (C, 1)), nn.BatchNorm2d(40), nn.ELU(), nn.Dropout(drop),
                                 nn.Conv2d(40, 40, 1))

    def forward(self, x):
        return self.net(x.unsqueeze(1)).flatten(1)


class ProjHead(nn.Module):
    def __init__(self, din, out, drop):
        super().__init__()
        self.lin = nn.Linear(din, out)
        self.res = nn.Sequential(nn.GELU(), nn.Linear(out, out), nn.Dropout(drop))
        self.ln = nn.LayerNorm(out)

    def forward(self, h):
        h = self.lin(h)
        return self.ln(h + self.res(h))


class TemporalSpatialEEG(nn.Module):
    def __init__(self, C, T, out=1024, drop=0.5):
        super().__init__()
        self.ts = TSConv(C, drop)
        with torch.no_grad():
            d = self.ts(torch.zeros(2, C, T)).shape[1]
        self.proj = ProjHead(d, out, drop)

    def forward(self, x):
        return self.proj(self.ts(x.float()))

    def trainable(self):
        return list(self.parameters())


class ChannelAttentionEEG(nn.Module):
    def __init__(self, C, T, out=1024, drop=0.5):
        super().__init__()
        nh = next(h for h in (5, 4, 2, 1) if T % h == 0)
        self.pos = nn.Parameter(torch.zeros(1, C, T))
        self.attn = nn.TransformerEncoderLayer(T, nh, dim_feedforward=2 * T, dropout=0.25, batch_first=True)
        self.ts = TSConv(C, drop)
        with torch.no_grad():
            d = self.ts(torch.zeros(2, C, T)).shape[1]
        self.proj = ProjHead(d, out, drop)

    def forward(self, x):
        return self.proj(self.ts(self.attn(x.float() + self.pos)))

    def trainable(self):
        return list(self.parameters())


def build_eeg_encoder(kind, n_chan, n_time, out=1024, drop=0.5):
    if kind == "projection":
        return ProjectionEEG(out, n_chan, n_time, drop)
    if kind == "channel_attention":
        return ChannelAttentionEEG(n_chan, n_time, out, drop)
    if kind == "temporal_spatial":
        return TemporalSpatialEEG(n_chan, n_time, out, drop)
    raise ValueError(kind)
