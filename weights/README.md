# AlphaRAE model files

The Full-M CLI stores all required files under `weights/v2/<owner>/<repository>/`. Run `python -m alpharae.v2 reconstruct --download-only` for K23 General at 256 or `python -m alpharae.v2 generate --download-only` for K7 text-to-RGBA. The pinned [codec](../configs/v2/codecs.json) and [text](../configs/v2/text.json) manifests include checksums. Use `--weights-dir` to select a different root.

## V1 K7 reconstruction

Download the original 256 × 256 RGBA checkpoint from [AlphaRAE-Reconstruction](https://huggingface.co/TonyZhan/AlphaRAE-Reconstruction). The loader uses the complete checkpoint at `weights/codec_k7.pt`.

```bash
python -m scripts.download_weights --codec k7
```

For training, the following command downloads the K7 RGB initializer, frozen DINOv3 encoder, AlexNet and LPIPS files with their notices.

```bash
python -m scripts.download_training_weights --codec k7
```
