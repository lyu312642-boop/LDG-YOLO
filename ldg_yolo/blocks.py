"""CDSF, SDRE, and FP32-stabilized residual DySample."""

import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.modules.block import C3k2
from ultralytics.nn.modules.conv import Concat

from ._inception import InceptionDWConv2d
from ._dysample import DySample


SDRE_KERNELS = {2: 3, 4: 5, 6: 7, 8: 11}
UPSAMPLE_NODES = (11, 14, 23)
CDSF_NODES = (12, 15, 18, 21, 24)


class SDRE(nn.Module):
    def __init__(self, channels, stage):
        super().__init__()
        hidden = max(32, channels // 4)
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(43818 + stage)
            self.reduce = nn.Sequential(nn.Conv2d(channels, hidden, 1, bias=False),
                                        nn.BatchNorm2d(hidden), nn.SiLU())
            self.mixer = InceptionDWConv2d(hidden, square_kernel_size=3,
                                          band_kernel_size=SDRE_KERNELS[stage], branch_ratio=.125)
            self.norm = nn.BatchNorm2d(hidden)
            self.expand = nn.Conv2d(hidden, channels, 1)
            nn.init.zeros_(self.expand.weight)
            nn.init.zeros_(self.expand.bias)

    def forward(self, x):
        return x + self.expand(F.silu(self.norm(self.mixer(self.reduce(x)))))


class C3k2WithSDRE(C3k2):
    def __init__(self, c1, c2, n=1, c3k=False, e=.5, g=1, shortcut=True, refine_stage=0):
        super().__init__(c1, c2, n, c3k, e, g, shortcut)
        # Keep the original state-dict key used by the selected checkpoint.
        self.inception_refine = SDRE(c2, refine_stage) if refine_stage else None

    def forward(self, x):
        out = super().forward(x)
        return self.inception_refine(out) if self.inception_refine is not None else out


class FP32DySample(DySample):
    def forward(self, x):
        offset = self.offset(x).float() * .25 + self.init_pos.float()
        with torch.autocast(device_type=x.device.type, enabled=False):
            return self.sample(x.float(), offset).to(x.dtype)


class DynamicUpsample(nn.Module):
    def __init__(self, channels, scale=2, node=0):
        super().__init__()
        self.scale = scale
        with torch.random.fork_rng(devices=[]):
            torch.manual_seed(44818 + node)
            self.sampler = FP32DySample(channels, scale=scale, style='lp', groups=4, dyscope=False)
        self.blend = nn.Parameter(torch.zeros(()))

    def forward(self, x):
        nearest = F.interpolate(x, scale_factor=self.scale, mode='nearest')
        sampled = self.sampler(x)
        return nearest + self.blend.tanh().to(x.dtype) * (sampled - nearest)


class CDSF(Concat):
    def __init__(self, dimension=1, enabled=False, c1=0, c2=0, node=0):
        super().__init__(dimension)
        self.enabled = enabled
        if enabled:
            with torch.random.fork_rng(devices=[]):
                torch.manual_seed(45818 + node)
                self.left = nn.Sequential(nn.Conv2d(c1, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.SiLU())
                self.right = nn.Sequential(nn.Conv2d(c2, 16, 1, bias=False), nn.GroupNorm(4, 16), nn.SiLU())
                self.context = nn.Conv2d(34, 34, 3, padding=1, groups=34)
                self.logits = nn.Conv2d(34, 2, 1)
                nn.init.zeros_(self.logits.weight)
                nn.init.zeros_(self.logits.bias)

    @staticmethod
    def detail(x):
        value = x.float()
        local = F.avg_pool2d(value, 3, stride=1, padding=1, count_include_pad=False)
        energy = (value - local).abs().mean(1, keepdim=True)
        scale = value.abs().mean(1, keepdim=True).clamp_min(1e-4)
        return (energy / scale).clamp_max(10.).to(x.dtype)

    def branch_weights(self, a, b):
        descriptor = torch.cat([self.left(a), self.right(b), self.detail(a), self.detail(b)], 1)
        return 2 * self.logits(F.silu(self.context(descriptor))).float().softmax(1)

    def forward(self, features):
        if not self.enabled:
            return super().forward(features)
        a, b = features
        weights = self.branch_weights(a, b)
        return torch.cat([a * weights[:, :1].to(a.dtype), b * weights[:, 1:].to(b.dtype)], self.d)
