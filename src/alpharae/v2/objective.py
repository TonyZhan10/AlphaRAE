"""Full-M reconstruction objective. Inputs use linear foreground RGB and straight alpha."""
from functools import lru_cache

import torch
from torch.nn import functional as F

from alpharae.data.rgba import linear_to_srgb
from .codec import Reader

# The channel indices below correspond to zero, 128/255 and one.
_LEVELS = (
    (1, 1, 1),
    (0, 0, 0),
    (2, 2, 2),
    (2, 0, 0),
    (0, 2, 0),
    (0, 0, 2),
    (2, 2, 0),
    (0, 2, 2),
    (2, 0, 2),
)


@lru_cache(maxsize=16)
def _index(device):
    with torch.inference_mode(False):
        return torch.tensor(_LEVELS, device=device, dtype=torch.long)


def background_mse(rgb, alpha, target, coverage):
    """Per-image, per-background MSE in encoded sRGB, before quantization/JPEG.

    rgb and target are straight sRGB BCHW, alpha and coverage are B1HW. Inputs
    are the floating point predictions and targets in [0, 1]. The output is
    B x 9 in the same order as the evaluation code.
    """
    if (
        rgb.ndim != 4
        or rgb.shape[1] != 3
        or target.shape != rgb.shape
        or alpha.shape != rgb[:, :1].shape
        or coverage.shape != alpha.shape
    ):
        raise ValueError("Expected equal size straight RGB and single-channel alpha")
    diff = alpha * rgb - coverage * target
    da = alpha - coverage
    # For background b, the composite residual is diff - b * da. Evaluate
    # each possible channel value once. Only gather after spatial reduction.
    table = torch.stack(
        [
            residual.square().mean((-2, -1))
            for residual in (diff, diff - (128 / 255) * da, diff - da)
        ],
        dim=1,
    )
    index = _index(rgb.device)
    return table.gather(1, index[None].expand(len(rgb), -1, -1)).mean(-1)


def composite_loss(color, a3, target, a):
    """Compute the smoothed error over all nine backgrounds.

    Pass the existing sRGB target tensor and ground truth alpha. Compute outside
    mixed precision. Each image and each backdrop have equal
    weight. Smoothing by half a byte level keeps the derivative finite at zero.
    """
    pred_rgb = color.float().clamp(0, 1)
    pred_a = a3.float().mean(1, keepdim=True).clamp(0, 1)
    errors = background_mse(pred_rgb, pred_a, target.float(), a.float())
    eps = 0.5 / 255
    # Rationalized sqrt(errors + eps**2) - eps, including exact zero.
    return (errors / (torch.sqrt(errors + eps * eps) + eps)).mean()


def edge_error(residual):
    # Sobel of the error equals the error of the two filtered images.
    kernel = (
        residual.new_tensor([[-1.0, 0.0, 1.0], [-2.0, 0.0, 2.0], [-1.0, 0.0, 1.0]]) / 8
    )
    kernels = torch.stack((kernel, kernel.T)).unsqueeze(1)
    return F.conv2d(residual.flatten(0, 1).unsqueeze(1), kernels).abs().mean()


def coverage_rmse(rgb, target, a):
    # Keep color gradients independent of predicted opacity. Ignore invisible pixels.
    # eps is half an sRGB code value, as in the nine-background term.
    q = ((rgb.float() - target) * a).square().mean((1, 2, 3))
    eps = .5 / 255
    return (q / ((q + eps * eps).sqrt() + eps)).mean()


def objective(x, color, a3, z, merge, metric):
    """Straight foreground, alpha and soft composite. Keep raw output gradients outside [0,1]."""
    a = x[:, 3:]
    target = linear_to_srgb(x[:, :3])
    visible = (a > 0).float()
    # Identical hard masks for the two images, determined only by ground truth.
    fg = ((color - target).abs() * visible).sum((1, 2, 3)) / (
        3 * visible.sum((1, 2, 3)).clamp_min(1)
    )
    opacity = (a3 - a).abs().mean()
    pred = Reader.rgba(color, a3)
    # Sample one of the eight RGB cube corners per asset, in linear light.
    bg = torch.randint(2, (len(x), 3, 1, 1), device=x.device).float()
    soft = linear_to_srgb(pred[:, :3] * pred[:, 3:] + bg * (1 - pred[:, 3:]))
    gt_soft = linear_to_srgb(x[:, :3] * a + bg * (1 - a))
    hard = color.clamp(0, 1) * visible + bg * (1 - visible)
    gt_hard = target * visible + bg * (1 - visible)
    comp = composite_loss(color, a3, target, a)
    edge = edge_error(
        torch.cat((a3.mean(1, keepdim=True) - a, soft - gt_soft, hard - gt_hard), dim=1)
    )
    loss = fg.mean() + 2 * opacity + comp + 1.5 * edge
    stats = {"fg_color": fg.mean(), "alpha_l1": opacity, "comp": comp, "edge": edge}
    if metric is not None:

        def down(t):
            return F.avg_pool2d(t, t.shape[-1] // 256) if t.shape[-1] > 256 else t

        views = torch.cat([down(t) for t in (a3.clamp(0, 1), soft, hard)])
        truth = torch.cat([down(t) for t in (a.expand_as(a3), gt_soft, gt_hard)])
        p = metric(views * 2 - 1, truth * 2 - 1).mean()
        loss = loss + 0.15 * p
        stats["lpips"] = p
    color_error = coverage_rmse(color, target, a)
    normalized = (z.float() - merge.mu) / merge.sd
    var, mean = torch.var_mean(normalized, dim=(0, 1), correction=0)
    moments = (mean.square() + ((var + 1e-6).sqrt() - 1).square()).mean()
    loss = loss + 0.5 * color_error + 0.01 * moments
    return loss, dict(stats, color_rmse=color_error, moments=moments)
