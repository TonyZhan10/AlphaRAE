"""Two DINOv3 views, one RAEv2 token grid, two low-rank decoder paths."""
import torch
from torch import nn
from torch.nn import functional as F
from safetensors.torch import load_file

from alpharae.runtime import ROOT
from alpharae.data.rgba import linear_to_srgb, srgb_to_linear
from alpharae.models.raev2_rgba import SDPAAttention
from encoders.vision_encoder import create_encoder
from stage1.rae import _load_decoder
from .assets import CODECS

WIDTH = 1024


def load_pt(path):
    return torch.load(path, map_location="cpu", weights_only=True, mmap=True)


class LayerMix(nn.Module):
    def __init__(self, k):
        super().__init__()
        self.rgb = nn.Parameter(torch.zeros(k))
        self.alpha = nn.Parameter(torch.zeros(k))

    @staticmethod
    def combine(taps, logits):
        with torch.autocast(logits.device.type, enabled=False):
            flat = torch.stack(taps).flatten(1).float()
            mix = torch.matmul(logits.softmax(0), flat).view_as(taps[-1])
            return mix + taps[-1].float().mean(1, keepdim=True)

    def forward(self, taps):
        color, opacity = zip(*(t.chunk(2) for t in taps))
        return self.combine(color, self.rgb), self.combine(opacity, self.alpha)


class Merge(nn.Module):
    """A per-patch input projection, spatial attention and a residual MLP, then a Z projection."""

    def __init__(self, width=1024, heads=16):
        super().__init__()
        self.heads = heads
        self.mix = nn.Linear(2 * width, width)
        self.norm = nn.LayerNorm(width)
        self.qkv = nn.Linear(width, 3 * width)
        self.proj = nn.Linear(width, width)
        self.ff = nn.Sequential(
            nn.LayerNorm(width),
            nn.Linear(width, width * 2),
            nn.GELU(),
            nn.Linear(width * 2, width),
        )
        self.out = nn.Linear(width, width)
        # Begin near RGB feature scale, with a nonzero alpha contribution in every token.
        with torch.no_grad():
            self.mix.weight.mul_(0.08)
            self.mix.weight[:, :width].diagonal().add_(0.7)
            self.mix.weight[:, width:].diagonal().add_(0.3)
            self.mix.bias.zero_()
            nn.init.eye_(self.out.weight)
            self.out.bias.zero_()

    def forward(self, rgb, alpha):
        pair = torch.cat((rgb, alpha), dim=-1)
        h = self.mix(pair)
        b, n, c = h.shape
        q, k, v = (
            self.qkv(self.norm(h)).view(b, n, 3, self.heads, -1).permute(2, 0, 3, 1, 4)
        )
        context = F.scaled_dot_product_attention(q, k, v)
        h = h + 0.1 * self.proj(context.transpose(1, 2).reshape(b, n, c))
        return self.out(h + 0.1 * self.ff(h))


class GridCrossAttention(nn.Module):
    """Each stream supplies the keys and values for the other stream."""

    def __init__(self):
        super().__init__()
        self.qkv = nn.Linear(WIDTH, 3 * 256, bias=False)
        self.up = nn.Linear(256, WIDTH, bias=False)
        nn.init.zeros_(self.up.weight)

    def forward(self, rgb, alpha):
        batch, n, _ = rgb.shape
        both = torch.cat((rgb, alpha), dim=0)
        packed = self.qkv(F.layer_norm(both, (WIDTH,)))
        q, k, v = packed.view(2 * batch, n, 3, 4, 64).permute(2, 0, 3, 1, 4)
        kr, ka = k.chunk(2)
        vr, va = v.chunk(2)
        ctx = F.scaled_dot_product_attention(q, torch.cat((ka, kr)), torch.cat((va, vr)))
        dr, da = self.up(ctx.transpose(1, 2).reshape(2 * batch, n, 256)).chunk(2)
        return rgb + dr, alpha + da


class FullM(nn.Module):
    def __init__(self, stats, size):
        super().__init__()
        self.side = size // 16
        self.core = Merge()
        self.local = nn.ModuleList([
            nn.Conv2d(WIDTH, WIDTH, 3, padding=1, groups=WIDTH, bias=False) for _ in range(2)
        ])
        for layer in self.local:
            nn.init.zeros_(layer.weight)
        self.cross = GridCrossAttention()
        self.gain = nn.Parameter(torch.zeros(WIDTH))
        self.shift = nn.Parameter(torch.zeros(WIDTH))

        def tokens(grid):
            grid = grid.detach().float()[None]
            if self.side != 16:
                grid = F.interpolate(grid, (self.side, self.side), mode="bilinear", align_corners=False)
            return grid.flatten(2).transpose(1, 2).contiguous()

        self.register_buffer("mu", tokens(stats["mean"]))
        self.register_buffer("sd", (tokens(stats["var"]) + 1e-5).sqrt())

    def refine(self, x, conv):
        grid = F.layer_norm(x, (WIDTH,)).transpose(1, 2).reshape(
            x.shape[0], WIDTH, self.side, self.side
        )
        return x + conv(grid).flatten(2).transpose(1, 2)

    def forward(self, rgb, alpha):
        if rgb.ndim != 3 or rgb.shape != alpha.shape or rgb.shape[1:] != (self.side**2, WIDTH):
            raise ValueError("Expected aligned RGB and alpha tokens on the selected patch grid")
        rgb = self.refine(rgb, self.local[0])
        alpha = self.refine(alpha, self.local[1])
        z0 = self.core(*self.cross(rgb, alpha))
        with torch.autocast(z0.device.type, enabled=False):
            return z0.float() + 0.1 * (
                (z0.float() - self.mu) * self.gain.tanh() + self.sd * self.shift.tanh()
            )


class DualLinear(nn.Module):
    def __init__(self, base):
        super().__init__()
        self.base = base

        def adapter(rank):
            up = nn.Linear(rank, base.out_features, bias=False)
            nn.init.zeros_(up.weight)
            return nn.Sequential(nn.Linear(base.in_features, rank, bias=False), up)

        self.rgb = adapter(128)
        self.alpha = adapter(64)

    def forward(self, x):
        rgb, alpha = x.chunk(2)
        change = torch.cat((self.rgb(rgb), self.alpha(alpha)), dim=0)
        return torch.add(self.base(x), change, alpha=4)


class Reader(nn.Module):
    def __init__(self, path, size):
        super().__init__()
        self.tokens = (size // 16) ** 2
        config = ROOT / "third_party/RAEv2/configs/decoder/ViTXL"
        self.vit = _load_decoder(str(config), WIDTH, 16, self.tokens)
        state = load_pt(path)
        if self.tokens != 256:
            pos = state["decoder_pos_embed"]
            grid = pos[:, 1:].transpose(1, 2).reshape(1, 1152, 16, 16)
            grid = F.interpolate(grid.float(), (64, 64), mode="bicubic", align_corners=False)
            patches = grid.flatten(2).transpose(1, 2).to(pos.dtype)
            state["decoder_pos_embed"] = torch.cat([pos[:, :1], patches], dim=1)
        self.vit.load_state_dict(state, strict=True)
        for block in self.vit.decoder_layers:
            block.attention.attention = SDPAAttention(block.attention.attention)
        self.vit.gradient_checkpointing = False
        self.vit.requires_grad_(False)
        for name, layer in list(self.vit.named_modules()):
            if isinstance(layer, nn.Linear):
                self.vit.set_submodule(name, DualLinear(layer))

    def predict(self, z):
        if z.ndim != 3 or z.shape[1:] != (self.tokens, WIDTH):
            raise ValueError("Expected a batch of joint tokens matching the decoder grid")
        paired = torch.cat((z, z), dim=0).float()
        logits = self.vit(paired, drop_cls_token=False, return_dict=True).logits
        rgb, a3 = self.vit.unpatchify(logits).float().chunk(2)
        return rgb, a3

    @staticmethod
    def rgba(rgb, a3):
        return torch.cat((srgb_to_linear(rgb.clamp(0, 1)), a3.mean(1, keepdim=True).clamp(0, 1)), 1)

    def forward(self, z):
        return self.rgba(*self.predict(z))


class AlphaRAE(nn.Module):
    """Use linear RGB and straight alpha in [0, 1]. The stored tokens are FP16."""

    def __init__(self, name, paths, *, from_rgb=False):
        super().__init__()
        cfg = CODECS["models"][name]
        self.size = cfg["resolution"]
        self.reader = Reader(paths["decoder"], self.size)
        if "encoder" in paths:
            k = cfg["k"]
            self.layers = list(range(11, 24, 2) if k == 7 else range(1, 24))
            taps = ".".join(map(str, self.layers))
            self.encoder = create_encoder(f"dinov3mls-vit-l16[layers={taps}]", device="cpu",
                                          resolution=self.size, pretrained=False)
            # Restore the two affine tensors for strict loading, then switch to
            # the non-affine normalization used by RAEv2 multi-layer features.
            self.encoder.model.norm = nn.LayerNorm(WIDTH)
            self.encoder.model.load_state_dict(load_pt(paths["encoder"]), strict=True)
            self.encoder.model.norm = nn.LayerNorm(WIDTH, elementwise_affine=False)
            self.encoder.requires_grad_(False)
            self.pool = LayerMix(k)
            self.merge = FullM(load_pt(paths["statistics"]), self.size)
        if not from_rgb:
            self.load_adapters(paths["adapter"])

    @torch.no_grad()
    def load_adapters(self, path):
        weights = load_file(str(path), device="cpu")
        if not hasattr(self, "encoder"):
            weights = {key: value for key, value in weights.items() if key.startswith("reader.")}
        params = {k: p for k, p in self.named_parameters() if p.requires_grad}
        if weights.keys() != params.keys():
            raise ValueError(f"Adapter keys do not match the model: {sorted(weights.keys() ^ params.keys())[:5]}")
        for key, p in params.items():
            if p.shape != weights[key].shape:
                raise ValueError(f"Invalid adapter shape for {key}")
            p.copy_(weights[key])

    def encode(self, x):
        if x.shape[1:] != (4, self.size, self.size):
            raise ValueError("Expected native-size RGBA input")
        rgb = linear_to_srgb(x[:, :3]).clamp(0, 1)
        opacity = x[:, 3:].expand(-1, 3, -1, -1)
        images = self.encoder.preprocess(torch.cat((rgb, opacity), 0) * 255)
        taps = self.encoder.model.get_intermediate_layers(images, n=self.layers, norm=True)
        return self.merge(*self.pool(taps)).half().contiguous()

    def decode(self, z):
        return self.reader(z)

    def forward(self, x, *, return_raw=False):
        z = self.encode(x)
        if return_raw:
            return (*self.reader.predict(z), z)
        return self.decode(z)

    def for_inference(self, device, bf16):
        self.eval().requires_grad_(False)
        if bf16:
            for module in self.modules():
                if isinstance(module, (nn.Linear, nn.Conv2d)):
                    module.bfloat16()
        return self.to(device)
