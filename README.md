# AlphaRAE

**Generating Transparent Images from Text with a Shared RGB and RGBA Autoencoder**

AlphaRAE generates transparent layers from English prompts and reconstructs existing RGB and RGBA images. Each output is a PNG with foreground color and a separate opacity channel, ready to place on a new background.

[Reconstruction weights](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction) · [Text-to-RGBA weights](https://huggingface.co/TonyZhan/AlphaRAE-Text-to-RGBA) · [Training recipe](docs/training.md) · [Results](docs/results) · [V1 code and models](docs/v1.md)

| Flame | Predicted opacity | Jellyfish | Predicted opacity |
|:---:|:---:|:---:|:---:|
| ![Flames](examples/v2/flames.png) | ![Flame alpha](examples/v2/flames-alpha.png) | ![Jellyfish](examples/v2/jellyfish.png) | ![Jellyfish alpha](examples/v2/jellyfish-alpha.png) |

These are direct RGBA outputs and their alpha channels. White in the opacity maps means opaque. The samples use seed 42 independently for each prompt, 50 Euler steps, CFG 6 and a time shift of 8. The reference batch contained 16 prompts. Single-image inference can differ slightly under BF16.

## Choose a model

| Input | Task | Recommended model |
| --- | --- | --- |
| English text | Generate a 256 × 256 RGBA image | K7 General with the Step 5,888 DoRA adapter |
| RGB or RGBA image | Reconstruct at 256 × 256 | K23 General 256 |
| RGB or RGBA image | Reconstruct at 1024 × 1024 | K23 General 1024 |
| ImageNet class ID | Generate a 256 × 256 RGBA image | [V1 class-conditioned generator](docs/v1.md#imagenet-class-conditioned-rgba-generation) |

## Quick start

Use a source checkout with Linux, Python 3.12 and PyTorch. The commands below use the CUDA 12.9 wheels. Choose the PyTorch build that matches your system.

```bash
git clone https://github.com/TonyZhan10/AlphaRAE.git
cd AlphaRAE
python3.12 -m venv .venv
source .venv/bin/activate
python -m pip install --upgrade pip
python -m pip install torch==2.10.0 torchvision==0.25.0 --index-url https://download.pytorch.org/whl/cu129
python -m pip install -e .
```

### Generate a transparent image from text

```bash
python -m alpharae.v2 generate \
  --prompt "A translucent yellow jellyfish with long, fine tentacles." \
  --seed 42 --output outputs/jellyfish.png --alpha-output outputs/jellyfish-alpha.png
```

The sampler uses Qwen3-0.6B and a [K7 text-to-image transformer](https://huggingface.co/quandao10/raev2-t2i-flux2syn2m-dinov3l-k7) adapted from its Step 50,000 EMA. It predicts joint tokens from the prompt and Gaussian noise. The K7 General decoder reads color and opacity directly from those tokens. Change `--steps`, `--cfg` or `--seed` to explore different samples.

### Reconstruct RGB or RGBA

```bash
python -m alpharae.v2 reconstruct --model k23-general-256 \
  --input examples/rgba.png --output outputs/reconstruction.png \
  --alpha-output outputs/reconstruction-alpha.png
```

Replace the input with an RGB or straight-alpha RGBA image. RGB pixels start with unit opacity. The loader preserves aspect ratio and uses transparent padding outside the image. The saved PNG contains 8-bit sRGB and straight alpha. The optional `--alpha-output` writes the same alpha channel as a grayscale PNG.

### Model downloads and offline use

The first run downloads the selected adapter and its matching upstream weights into `weights/v2/`. Budget about 3.36 GB for one reconstruction configuration or 14.3 GB for generation. Shared files are reused. The [codec](configs/v2/codecs.json) and [generator](configs/v2/text.json) manifests pin revisions and SHA-256 checksums.

```bash
python -m alpharae.v2 reconstruct --model k23-general-1024 --download-only
python -m alpharae.v2 generate --download-only
```

For offline use, copy the full `weights/v2/` directory and add `--offline` to the inference command. Use `--weights-dir PATH` to change the cache root. The CLI selects BF16 mixed precision on compatible CUDA devices and FP32 otherwise. Use `--device cpu` or `--precision fp32` to override the defaults.

## Reconstruction results

| Model | Size | EMA step | AIM-500 PSNR ↑ | Alpha Test 402 PSNR ↑ | Dev793 PSNR ↑ |
| --- | ---: | ---: | ---: | ---: | ---: |
| [k7-imagenet-256](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction/blob/main/v2/k7-imagenet-256.safetensors) | 256 | 10,800 | 29.50 | 29.43 | 34.34 |
| [k7-general-256](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction/blob/main/v2/k7-general-256.safetensors) | 256 | 10,800 | 30.42 | 30.29 | 35.37 |
| [k23-imagenet-256](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction/blob/main/v2/k23-imagenet-256.safetensors) | 256 | 10,800 | 36.62 | 36.67 | 40.64 |
| [k23-general-256](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction/blob/main/v2/k23-general-256.safetensors) | 256 | 10,800 | 37.48 | 37.58 | 41.53 |
| [k23-imagenet-1024](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction/blob/main/v2/k23-imagenet-1024.safetensors) | 1024 | 14,580 | 40.86 | 39.88 | 43.30 |
| [k23-general-1024](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction/blob/main/v2/k23-general-1024.safetensors) | 1024 | 14,580 | 41.19 | 40.35 | 43.91 |

Scores are whole-image PSNR in dB averaged over nine JPEG composites. AIM-500 gives equal weight to each of seven categories. Alpha Test 402 and the development set Dev793 give each image equal weight. The [full results](docs/results/reconstruction.csv) include the resolution-matched AlphaVAE-FLUX baseline, LPIPS and opacity error.

K23 General at 1024 × 1024 improves mean PSNR over AlphaVAE-FLUX by 2.59 dB on AIM-500 and 2.28 dB on Alpha Test 402. On [96 opaque RGB images](docs/results/rgb.csv) at 256 × 256, the K23 General model reaches 37.04 dB before compositing, compared with 31.28 dB for its original RGB decoder.

For generation, [640 English prompts](docs/results/text.csv) yield mean CLIP cosine scores of 0.3225 on black and 0.3234 on white. These scores measure the alignment of the visible composite with its prompt. The example alpha maps above show how the generated layers reveal a background.

## How AlphaRAE works

![Shared RGB and RGBA encoder, fusion and text-conditioned sampling](docs/architecture.png)

**K7 and K23** select seven or 23 layers of a frozen DINOv3-L/16 encoder. Full-M learns separate layer mixtures for foreground color and opacity. It applies local convolutions and bidirectional cross-attention, then projects the two streams onto one grid of 1,024-channel tokens. A single RAEv2 decoder uses separate low-rank updates for color and alpha.

**ImageNet and General** identify the RAEv2 RGB initialization. Both retain the RGB token dimensions. The FP16 grid takes 512 KiB at 256 × 256 and 8 MiB at 1024 × 1024, 16 times the corresponding AlphaVAE-FLUX latent size. See [measured runtime and memory](docs/results/timing.csv) and the [fusion ablation](docs/results/ablation.csv).

## Earlier releases and attribution

The [V1 guide](docs/v1.md) preserves the original reconstruction, training and [ImageNet generation](https://huggingface.co/TonyZhan/AlphaRAE-ImageNet) commands. The V1 checkpoints and the Full-M adapters have distinct formats.

AlphaRAE builds on [RAE](https://github.com/bytetriper/RAE), [RAEv2](https://github.com/nanovisionx/RAEv2), [DINOv3](https://github.com/facebookresearch/dinov3) and [RAEv2 T2I K7](https://huggingface.co/quandao10/raev2-t2i-flux2syn2m-dinov3l-k7). See [THIRD_PARTY.md](THIRD_PARTY.md) and the upstream terms before reuse. The [MIT license](LICENSE) applies to the project code. RAEv2 and DINOv3 retain their own licenses.
