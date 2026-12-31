# Training AlphaRAE

The release contains [model definitions](../src/alpharae/v2/codec.py), the [Full-M loss](../src/alpharae/v2/objective.py), the [DoRA sampler](../src/alpharae/v2/generation.py) and the recipes below. Use your own licensed images. The original multi-node scheduler, storage caches, datasets and optimizer states are outside this release. The commands in [the original guide](v1.md) train the earlier architecture.

## RGB and RGBA reconstruction

Every pass covers 99,186 transparent layers and 24,999 opaque images. The two branches share a frozen DINOv3-L/16 encoder. K7 uses zero-based layers 11, 13, 15, 17, 19, 21 and 23. K23 uses layers 1 through 23. Both streams add the last selected block's spatial mean. Each learns its own softmax over the selected features.

The frozen RAEv2 ViT-XL decoder reads the same code twice. The two reads share the base weights. All 170 linear layers receive separate RGB and opacity LoRAs of ranks 128 and 64, each scaled by 4. At 1024 × 1024, bicubic interpolation expands the patch positions while preserving the class token. Bilinear interpolation expands the RGB means and variances separately.

| Setting | 256 × 256 | 1024 × 1024 |
| --- | ---: | ---: |
| Global examples per update | 574 or 575 | 255 or 256 |
| Updates per pass | 216 | 486 |
| Released EMA step | 10,800 | 14,580 |
| Peak learning rate for fusion | 0.0001 | 0.00005 |
| Peak learning rate for layer mixtures | 0.001 | 0.001 |
| Peak learning rate for decoder adapters | 0.0002 | 0.00005 |
| Cosine schedule minimum step | 8,640 | 19,440 |

All six models use AdamW, weight decay 0.01, 100 warmup steps, EMA decay 0.99 and seed 982. The final learning rate is one tenth of the peak. At 256 it stays at the floor after Step 8,640. The 1024 checkpoints were taken before the end of their schedule. At 1024 we clip the gradient norms of fusion, layer mixing and each decoder adapter to 4, 0.1 and 1 before synchronization. The global limit is 1.

### Compute a training loss

The following fragment initializes the trainable modules from scratch over a frozen RGB backbone. To fine-tune an existing Full-M adapter, set `from_rgb=False` in both calls. Supply a training batch `x` of straight linear RGBA tensors with shape `[B,4,H,W]` in [0,1]. Use unit opacity on RGB inputs.

```python
import lpips
import torch
from alpharae.v2.assets import codec_paths
from alpharae.v2.codec import AlphaRAE
from alpharae.v2.objective import objective

name = "k23-general-256"
paths = codec_paths(name, "weights/v2", from_rgb=True)
net = AlphaRAE(name, paths, from_rgb=True).cuda()
net.encoder.eval()
net.reader.vit.eval()
metric = lpips.LPIPS(net="alex").eval().requires_grad_(False).cuda()

def training_loss(x):
    with torch.autocast("cuda", dtype=torch.bfloat16):
        rgb, alpha3, z = net(x, return_raw=True)
    loss, parts = objective(x, rgb, alpha3, z, net.merge, metric)
    return loss
```

The loss combines foreground L1, three-channel opacity L1, nine-background composite error, Sobel edges, LPIPS, opacity-weighted foreground error and standardized latent moments. Their coefficients are 1, 2, 1, 1.5, 0.15, 0.5 and 0.01. The nine backgrounds are black, white, gray, red, green, blue, yellow, cyan and magenta. Training uses floating-point colors. The [benchmark](results/reconstruction.csv) uses JPEG composites. The two opacity columns in that file use the unit interval. The [fusion ablation](results/ablation.csv) scales opacity errors by 1,000.

## Text to RGBA

We freeze the K7 General 256 codec and Qwen3-0.6B. We initialize the denoiser from the [K7 RGB Step 50,000 EMA](https://huggingface.co/quandao10/raev2-t2i-flux2syn2m-dinov3l-k7). The training set comprises 8,719 AlphaAnything assets, 6,818 AlphaVAE layers and 807 selected VideoMatte240K frames. Each pass covers all 16,344 examples in 64 updates. Select a short caption with probability 0.75 and a long one otherwise. Drop the caption with probability 0.1.

We update 212 projections with rank-32 DoRA at unit scale. They include 120 attention and 90 feed-forward projections plus two output projections. Training uses AdamW, seed 987, a peak learning rate of 0.0001, 150 warmup updates, cosine decay to 20% of peak and EMA decay 0.98. Relative rates are 1 for attention, 0.8 for feed-forward layers, 1.15 for the output and 0.5 for the magnitudes. The released checkpoint is the EMA at Step 5,888.

Standardize the K7 codes at every position and channel using statistics measured on the captioned training set. For a stratified logit-normal draw `u`, use `t = 8u / (1 + 7u)` and interpolate between the standardized code and Gaussian noise. The intermediate and final predictions target the clean code. Divide their MSE by `max(t, 0.05)²`.

Undo standardization and decode the final prediction. Apply weights of 0.18 to visible color, 0.16 to opacity, 0.08 to black and white composites, 0.05 to boundary differences, 0.06 to pooled coverage and 0.05 to pooled premultiplied color. Pool on 16 × 16 and 4 × 4 grids. Multiply the image losses by `min(1, step / 150) * clip((0.95 - t) / 0.30, 0, 1)`. Cap the pixel gradient norm at 35% of the latent gradient norm per example at the final prediction.

The [generation results](results/text.csv) use one sample per English prompt with seed 42, 50 Euler steps, CFG 6 and time shift 8. CLIP cosine uses ViT-B/32. The aesthetic predictor uses ViT-L/14 features.
