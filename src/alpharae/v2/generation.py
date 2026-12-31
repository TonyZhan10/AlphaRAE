"""Direct text-to-RGBA sampling in the K7 General latent space."""
from types import SimpleNamespace

import torch
from safetensors.torch import load_file

from .assets import TEXT
from .codec import AlphaRAE, load_pt

from configs.stage2 import ConditioningArchConfig, GuidanceConfig, CFGConfig, IGConfig
from stage2.models.DDT import DiTwDDTHeadIG
from stage2.models.embedders.text_encoder import TextEncoder
from stage2.transport import create_sampler, create_transport
from utils.guidance_utils import get_model_forward_fn


@torch.no_grad()
def fuse_dora(model, tensors):
    """Fold rank-32 updates and per-output magnitudes into the RGB EMA."""
    paths = sorted(k.removesuffix(".magnitude") for k in tensors if k.endswith(".magnitude"))
    if len(paths) != TEXT["adapted_linears"] or TEXT["rank"] != TEXT["alpha"]:
        raise ValueError("Expected the K7 rank-32 DoRA adapter with unit scaling")
    for path in paths:
        layer = model.get_submodule(path.removeprefix("head."))
        weight = layer.weight.float()
        a = tensors.pop(path + ".down.weight").float()
        b = tensors.pop(path + ".up.weight").float()
        magnitude = tensors.pop(path + ".magnitude").float()
        cross = ((weight @ a.T) * b).sum(1)
        delta = ((b @ (a @ a.T)) * b).sum(1)
        norm = (weight.square().sum(1) + 2 * cross + delta).clamp_min(1e-16).sqrt()
        layer.weight.copy_((weight + b @ a) * (magnitude / norm)[:, None])
    if tensors:
        raise ValueError("Unexpected keys in the generator adapter")


class Generator:
    def __init__(self, paths, device, bf16=True):
        self.device, self.bf16 = torch.device(device), bf16
        self.text = TextEncoder(str(paths["qwen"]), max_length=256).eval().requires_grad_(False).to(device)
        with torch.device("meta"):
            self.model = DiTwDDTHeadIG(
                input_size=16, patch_size=[1, 1], in_channels=1024, hidden_size=[1440, 2048],
                depth=[28, 2], num_heads=[20, 16], mlp_ratio=4., base_model_depth=8,
                num_classes=1, cond_arch=ConditioningArchConfig(num_t_tokens=4, num_c_tokens=256),
                condition_type="text", context_dim=self.text.feature_dim,
            )
        self.model.load_state_dict(load_pt(paths["base"])["ema"], strict=True, assign=True)
        self.model.eval().requires_grad_(False).to(device)
        adapter = load_file(str(paths["dora"]), device=str(self.device))
        self.mean, self.std = adapter.pop("stats.mean"), adapter.pop("stats.std")
        fuse_dora(self.model, adapter)
        self.codec = AlphaRAE(TEXT["codec"], paths).for_inference(device, bf16=False)

    @torch.no_grad()
    def sample(self, prompts, seed=42, steps=50, cfg=6.0):
        """Use the same initial noise for each prompt in the batch."""
        if steps < 1 or cfg < 1 or not prompts:
            raise ValueError("Specify a prompt, positive step count and CFG >= 1")
        guidance = GuidanceConfig(cfg=CFGConfig(scale=cfg), ig=IGConfig(scale=0.))
        config = SimpleNamespace(prediction="x", time_dist_type="logit-normal_0_1", t_eps=0.05)
        transport = create_transport(config, time_dist_shift=8.)
        ode = create_sampler(transport, guidance).sample_ode(num_steps=steps)
        forward, kwargs = get_model_forward_fn(self.model, guidance)
        count = len(prompts)
        rng = torch.Generator(device=self.device).manual_seed(seed)
        noise = torch.randn((1024, 16, 16), generator=rng, device=self.device).repeat(count, 1, 1, 1)
        cond = self.text(prompts)
        context, mask = cond["tokens"], cond["attention_mask"]
        if guidance.use_cfg:
            blank = self.text([""] * count)
            context = torch.cat((context, blank["tokens"]))
            mask = torch.cat((mask, blank["attention_mask"]))
            noise = noise.repeat(2, 1, 1, 1)
        with torch.autocast(self.device.type, dtype=torch.bfloat16, enabled=self.bf16):
            z = ode(noise, forward, context=context, attn_mask=mask, **kwargs)[-1][:count]
            raw = (z.float() * self.std + self.mean).flatten(2).transpose(1, 2).half().contiguous()
            return self.codec.decode(raw)
