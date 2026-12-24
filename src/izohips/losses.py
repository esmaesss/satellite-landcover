"""Masked, patch-centred losses. All inputs: pred (B,C,H,W) in normalised height units (metres / sigma_h),
target t (B,1,H,W) in metres, mask m (B,1,H,W) bool. Only usable pixels contribute anywhere."""
import torch


def masked_center(z, m):
    """subtract the mean over usable pixels of each sample (the prediction's free offset)"""
    m = m.to(z.dtype)
    mu = (z * m).sum((-2, -1), keepdim=True) / m.sum((-2, -1), keepdim=True).clamp_min(1)
    return z - mu


def _mean(v, m):
    m = m.to(v.dtype)
    return (v * m).sum() / m.sum().clamp_min(1)


def grad_l1(p, t, m):
    """L1 between horizontal and vertical neighbour differences, only where both pixels are usable"""
    mx = m[..., :, 1:] & m[..., :, :-1]
    my = m[..., 1:, :] & m[..., :-1, :]
    ex = (p[..., :, 1:] - p[..., :, :-1]) - (t[..., :, 1:] - t[..., :, :-1])
    ey = (p[..., 1:, :] - p[..., :-1, :]) - (t[..., 1:, :] - t[..., :-1, :])
    return 0.5 * (_mean(ex.abs(), mx) + _mean(ey.abs(), my))


def pool2(z, m):
    """masked 2x2 mean pooling; a coarse pixel is valid only if all four children are usable"""
    mf = m.to(z.dtype)
    num = torch.nn.functional.avg_pool2d(z * mf, 2)
    den = torch.nn.functional.avg_pool2d(mf, 2)
    return num / den.clamp_min(1e-6), den > 0.999


def multiscale_grad(p, t, m, sigma_g, K):
    """Gradient matching on the residual R = p - t at K scales (MiDaS, Ranftl et al. 2022, Eq. 11; K=4 there).
    At scale k the pixel spacing is 2^k x 10 m, so neighbour differences are normalised by sigma_g * 2^k.
    K = 1 is exactly grad_l1(p, t, m) / sigma_g."""
    r = p - t
    zero = torch.zeros_like(r)
    tot = 0.0
    for k in range(K):
        if k > 0:
            r, m = pool2(r, m)
            zero = torch.zeros_like(r)
        tot = tot + grad_l1(r, zero, m) / (sigma_g * 2 ** k)
    return tot / K


class HeightLoss(torch.nn.Module):
    """L = L1(centre(pred) - t) / sigma_h  +  lam * L1(grad pred - grad t) / sigma_g      (kind="l1")
       L = |r| / b + log b  (Laplace NLL, r = centred residual / sigma_h)  +  lam * gradient term   (kind="laplace")
    Both terms are dimensionless and O(1): sigma_h = std of centred training targets, sigma_g = std of training
    neighbour differences (fixes the scale problem of the original plan where the gradient term vanished).
    scale_invariant=True divides the residual by each patch's own relief so flat patches weigh as much as mountains.
    """

    def __init__(self, sigma_h, sigma_g, lam=1.0, kind="l1", scale_invariant=False, grad_scales=1):
        super().__init__()
        self.sh, self.sg, self.lam, self.kind, self.si = float(sigma_h), float(sigma_g), float(lam), kind, scale_invariant
        self.K = int(grad_scales)

    def forward(self, out, t, m):
        p = masked_center(out[:, :1] * self.sh, m)           # metres
        r = (p - t) / self.sh
        if self.si:
            mf = m.to(t.dtype)
            n = mf.sum((-2, -1), keepdim=True).clamp_min(1)
            rel = torch.sqrt((t ** 2 * mf).sum((-2, -1), keepdim=True) / n) / self.sh
            r = r / (rel + 0.1)
        if self.kind == "laplace":
            logb = out[:, 1:2].clamp(-7, 7)
            data = _mean(r.abs() * torch.exp(-logb) + logb, m)
        else:
            data = _mean(r.abs(), m)
        g = multiscale_grad(p, t, m, self.sg, self.K) if self.lam > 0 else torch.zeros((), device=t.device)
        total = data + self.lam * g
        return total, {"data": float(data.detach()), "grad": float(g.detach())}
