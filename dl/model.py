"""Small residual U-Net: output = low-rank prior + learned correction."""
import torch
import torch.nn as nn
import torch.nn.functional as F


def block(cin, cout):
    g = lambda c: nn.GroupNorm(8 if c % 8 == 0 else 1, c)
    return nn.Sequential(nn.Conv2d(cin, cout, 3, padding=1), g(cout), nn.LeakyReLU(0.1, True),
                         nn.Conv2d(cout, cout, 3, padding=1), g(cout), nn.LeakyReLU(0.1, True))


class LRTBSN(nn.Module):
    def __init__(self, in_ch, base=32, depth=4, residual=True):
        super().__init__()
        self.residual = residual
        ch = [base * 2 ** i for i in range(depth)]           # 32-64-128-256
        self.enc = nn.ModuleList()
        c = in_ch
        for co in ch:
            self.enc.append(block(c, co))
            c = co
        self.dec = nn.ModuleList()
        self.up = nn.ModuleList()
        for co in reversed(ch[:-1]):
            self.up.append(nn.ConvTranspose2d(c, co, 2, stride=2))
            self.dec.append(block(2 * co, co))
            c = co
        self.head = nn.Conv2d(c, 1, 1)
        nn.init.zeros_(self.head.weight)                      # start exactly at the prior
        nn.init.zeros_(self.head.bias)

    def forward(self, x):
        prior = x[:, -1:]                                     # last channel = L_t
        H, W = x.shape[-2:]
        m = 2 ** (len(self.enc) - 1)
        ph, pw = (-H) % m, (-W) % m
        h = F.pad(x, (0, pw, 0, ph), mode="reflect") if ph or pw else x
        skips = []
        for i, e in enumerate(self.enc):
            h = e(h)
            if i < len(self.enc) - 1:
                skips.append(h)
                h = F.max_pool2d(h, 2)
        for u, d in zip(self.up, self.dec):
            h = u(h)
            h = d(torch.cat([h, skips.pop()], 1))
        out = self.head(h)[..., :H, :W]
        return prior + out if self.residual else out
