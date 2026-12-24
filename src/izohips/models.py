"""Networks. Every model maps (B,4,H,W) -> (B,out_ch,H,W); channel 0 = height (normalised units),
channel 1 (if out_ch == 2) = log of the Laplace scale b (per-pixel uncertainty)."""
import torch
import torch.nn as nn
import segmentation_models_pytorch as smp


class ZeroModel(nn.Module):
    """Predicts 0 = the patch mean everywhere. Lower bound every model must beat."""

    def __init__(self, out_ch=1):
        super().__init__()
        self.out_ch = out_ch
        self.dummy = nn.Parameter(torch.zeros(1))

    def forward(self, x):
        return torch.zeros(x.shape[0], self.out_ch, *x.shape[2:], device=x.device) + 0 * self.dummy


class PixelMLP(nn.Module):
    """MLP on the 15x15x4 neighbourhood of every pixel, applied as a sliding window.

    A 15x15 convolution followed by 1x1 convolutions is exactly a fully connected network with shared weights
    evaluated at each pixel (900 inputs -> hidden -> hidden -> 1), so the whole map is produced in one pass and the
    model is trained with the same patch-centred loss as the other networks."""

    def __init__(self, in_ch=4, k=15, hidden=256, out_ch=1):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(in_ch, hidden, k, padding=k // 2, padding_mode="reflect"), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, hidden, 1), nn.ReLU(inplace=True),
            nn.Conv2d(hidden, out_ch, 1))

    def forward(self, x):
        return self.net(x)


def _cbr(i, o, d=1):
    return nn.Sequential(nn.Conv2d(i, o, 3, padding=d, dilation=d, bias=False), nn.BatchNorm2d(o), nn.ReLU(inplace=True))


class SimpleCNN(nn.Module):
    """Plain fully-convolutional CNN without pre-training or skip connections.
    Three stride-2 stages widen the receptive field (148 px measured by input gradients), bilinear upsampling restores
    full resolution."""

    def __init__(self, in_ch=4, w=48, out_ch=1):
        super().__init__()
        self.body = nn.Sequential(
            _cbr(in_ch, w), _cbr(w, w), nn.MaxPool2d(2),
            _cbr(w, 2 * w), _cbr(2 * w, 2 * w), nn.MaxPool2d(2),
            _cbr(2 * w, 4 * w), _cbr(4 * w, 4 * w, 2), nn.MaxPool2d(2),
            _cbr(4 * w, 4 * w, 2), _cbr(4 * w, 4 * w, 4))
        self.head = nn.Sequential(nn.Upsample(scale_factor=8, mode="bilinear", align_corners=False),
                                  _cbr(4 * w, w), nn.Conv2d(w, out_ch, 1))

    def forward(self, x):
        return self.head(self.body(x))


def _fix_first_conv(model):
    """Inputs arrive as (R, G, B, NIR). smp copies ImageNet weights cyclically for in_channels=4 ([R, G, B, R], so
    NIR would get the R filter) and rescales all by 3/4. Put the ImageNet R, G, B filters back on the R, G, B inputs and
    give NIR the mean of them; the 3/4 factor is kept on all four so the summed response matches a 3-channel input."""
    conv = None
    for mod in model.encoder.modules():
        if isinstance(mod, nn.Conv2d):
            conv = mod
            break
    assert conv is not None and conv.in_channels == 4
    with torch.no_grad():
        w = conv.weight            # (out, 4, k, k), currently [R,G,B,R] * 3/4
        rgb = w[:, :3] * (4 / 3)
        conv.weight.copy_(torch.cat([rgb, rgb.mean(1, keepdim=True)], 1) * (3 / 4))
        # total input energy kept close to the original 3-channel net: 4 channels, each scaled 3/4
    return conv


def build_model(name, out_ch=1, encoder="resnet34", pretrained=True, dropout=0.0):
    if name == "zero":
        return ZeroModel(out_ch)
    if name == "mlp":
        return PixelMLP(out_ch=out_ch)
    if name == "cnn":
        return SimpleCNN(out_ch=out_ch)
    if name in ("unet", "unetpp"):
        cls = smp.Unet if name == "unet" else smp.UnetPlusPlus
        m = cls(encoder_name=encoder, encoder_weights="imagenet" if pretrained else None, in_channels=4,
                classes=out_ch, decoder_attention_type="scse" if name == "unet" else None)
        if pretrained:
            _fix_first_conv(m)
        if dropout > 0:
            m.segmentation_head = nn.Sequential(nn.Dropout2d(dropout), m.segmentation_head)
        return m
    raise ValueError(name)


def n_params(m):
    return sum(p.numel() for p in m.parameters() if p.requires_grad)
