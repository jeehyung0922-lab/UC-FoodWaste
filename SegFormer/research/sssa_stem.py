"""Three-branch S-SSA input projection for the 19-band SegFormer experiment."""
import torch
from torch import nn

MODES = {
    "full": ("rgb", "msi", "thermal"),
    "no_msi": ("rgb", "thermal"),
    "no_thermal": ("rgb", "msi"),
    "rgb_only": ("rgb",),
}

STEM_SPEC = {
    "name": "sssa_segformer_b0_v1", "channels": {"rgb": 3, "msi": 15, "thermal": 1},
    "rgb_thermal": {"out": 32, "kernel": 7, "stride": 4, "padding": 3},
    "msi": {"pool_kernel": 2, "pool_stride": 2, "spectral_conv_out": 16,
            "spectral_kernel": [9, 1, 1], "spectral_padding": [4, 0, 0],
            "projection": [240, 32, 3, 2, 1]},
    "fusion": {"channels": [96, 32, 32, 32], "kernel": 3, "stride": 1, "padding": 1, "bias": False},
    "cbam": {"order": ["channel", "spatial"], "reduction": 16, "spatial_kernel": 7,
             "padding": 3, "spatial_bias": False, "mlp_bias": True},
    "activation": "SiLU", "normalization": "BatchNorm",
    "modality_dropout": False, "sensor_presence_mask": False,
}


class CBAM(nn.Module):
    def __init__(self, channels, dims):
        super().__init__()
        hidden = max(1, channels // 16)
        self.channel = nn.Sequential(nn.Linear(channels, hidden), nn.ReLU(), nn.Linear(hidden, channels))
        conv = nn.Conv3d if dims == 3 else nn.Conv2d
        self.spatial = conv(2, 1, 7, padding=3, bias=False)
        self.axes = tuple(range(2, dims + 2))

    def forward(self, features):
        channel = (self.channel(features.mean(self.axes)) + self.channel(features.amax(self.axes))).sigmoid()
        gated = features * channel.view(*channel.shape, *([1] * len(self.axes)))
        spatial = torch.cat((gated.mean(1, keepdim=True), gated.amax(1, keepdim=True)), dim=1)
        return gated * self.spatial(spatial).sigmoid()


def conv2(source, target, kernel, stride, padding):
    return nn.Sequential(nn.Conv2d(source, target, kernel, stride=stride, padding=padding, bias=False),
                         nn.BatchNorm2d(target), nn.SiLU())


class MSI(nn.Module):
    def __init__(self):
        super().__init__()
        self.pool = nn.AvgPool2d(2, stride=2)
        self.spectral = nn.Sequential(nn.Conv3d(1, 16, (9, 1, 1), padding=(4, 0, 0), bias=False),
                                      nn.BatchNorm3d(16), nn.SiLU(), CBAM(16, 3))
        self.project = conv2(240, 32, 3, 2, 1)

    def forward(self, bands):
        features = self.spectral(self.pool(bands).unsqueeze(1))
        return self.project(features.flatten(1, 2))


class SSSAStem(nn.Module):
    def __init__(self):
        super().__init__()
        self.rgb = conv2(3, 32, 7, 4, 3)
        self.msi = MSI()
        self.thermal = conv2(1, 32, 7, 4, 3)
        self.fusion = nn.Sequential(*(nn.Sequential(conv2(source, 32, 3, 1, 1), CBAM(32, 2))
                                      for source in (96, 32, 32)))

    def forward(self, inputs, *, mode="full"):
        if inputs.ndim != 4 or inputs.shape[1] != 19 or any(n % 4 for n in inputs.shape[-2:]):
            raise ValueError("Expected NCHW with 19 ordered bands and spatial dimensions divisible by 4")
        active = MODES[mode]
        if mode != "full" and (self.training or not torch.is_inference_mode_enabled()):
            raise ValueError("Sensor removal requires eval and torch.inference_mode()")
        rgb = self.rgb(inputs[:, :3])
        msi = self.msi(inputs[:, 3:18]) if "msi" in active else torch.zeros_like(rgb)
        thermal = self.thermal(inputs[:, 18:]) if "thermal" in active else torch.zeros_like(rgb)
        return self.fusion(torch.cat((rgb, msi, thermal), dim=1))
