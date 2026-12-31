"""Run the public Full-M models from a source checkout."""
import argparse
from pathlib import Path

import torch

from .assets import CODECS, TEXT, codec_paths, generation_paths
from alpharae.data.rgba import save_rgba


def _input(path, device, size=256):
    """Resize with straight-alpha input and center non-square images on a transparent canvas."""
    import numpy as np
    from PIL import Image
    from alpharae.data.rgba import srgb_to_linear
    with Image.open(path) as image:
        rgba = image.convert("RGBA")
    scale = size / max(rgba.size)
    w, h = (max(1, round(n * scale)) for n in rgba.size)
    if rgba.size != (w, h):
        rgba = rgba.resize((w, h), Image.Resampling.BILINEAR)
    if (w, h) != (size, size):
        canvas = Image.new("RGBA", (size, size))
        canvas.paste(rgba, ((size - w) // 2, (size - h) // 2))
        rgba = canvas
    data = torch.from_numpy(np.array(rgba, copy=True)[None]).to(device)
    image = data.permute(0, 3, 1, 2).contiguous().float() / 255
    alpha = image[:, 3:]
    color = srgb_to_linear(image[:, :3])
    color = torch.where(alpha > 0, color * alpha / alpha.clamp_min(1e-8), 0)
    return torch.cat((color, alpha), 1)


def run():
    parser = argparse.ArgumentParser(description=__doc__)
    common = argparse.ArgumentParser(add_help=False)
    common.add_argument("--weights-dir", type=Path, default=Path("weights/v2"))
    common.add_argument("--offline", action="store_true")
    common.add_argument("--download-only", action="store_true")
    common.add_argument("--output", type=Path)
    common.add_argument("--alpha-output", type=Path, help="Optional grayscale alpha PNG")
    common.add_argument("--device", default="cuda" if torch.cuda.is_available() else "cpu")
    common.add_argument("--precision", choices=["bf16", "fp32"], default=None)
    commands = parser.add_subparsers(dest="action", required=True)
    rec = commands.add_parser("reconstruct", parents=[common])
    rec.add_argument("--model", choices=sorted(CODECS["models"]), default="k23-general-256")
    rec.add_argument("--input", type=Path)
    gen = commands.add_parser("generate", parents=[common])
    gen.add_argument("--prompt")
    gen.add_argument("--seed", type=int, default=TEXT["sampling"]["seed"])
    gen.add_argument("--steps", type=int, default=TEXT["sampling"]["steps"])
    gen.add_argument("--cfg", type=float, default=TEXT["sampling"]["cfg"])
    args = parser.parse_args()
    reconstruct = args.action == "reconstruct"
    if not args.download_only:
        if not args.output or args.output.suffix.lower() != ".png":
            parser.error("Choose a PNG path with --output")
        if reconstruct and (not args.input or not args.input.is_file()):
            parser.error("Pass an existing image with --input")
        if not reconstruct and not args.prompt:
            parser.error("Pass a text description with --prompt")
        if reconstruct and args.input.resolve() == args.output.resolve():
            parser.error("Use different input and output paths")
        if args.alpha_output:
            if args.alpha_output.suffix.lower() != ".png":
                parser.error("--alpha-output must be a PNG")
            if args.alpha_output.resolve() == args.output.resolve() or (
                reconstruct and args.alpha_output.resolve() == args.input.resolve()
            ):
                parser.error("Choose a separate file for the alpha channel")
    if reconstruct:
        paths = codec_paths(args.model, args.weights_dir, args.offline)
    else:
        paths = generation_paths(args.weights_dir, args.offline)
    if args.download_only:
        print("Verified the model files in", args.weights_dir)
        return

    device = torch.device(args.device)
    native = device.type == "cuda" and torch.cuda.is_bf16_supported()
    bf16 = args.precision == "bf16" or (args.precision is None and native)
    with torch.no_grad():
        if reconstruct:
            from .codec import AlphaRAE
            net = AlphaRAE(args.model, paths).for_inference(device, bf16)
            x = _input(args.input, device, net.size)
            with torch.autocast(device.type, dtype=torch.bfloat16, enabled=bf16, cache_enabled=False):
                y = net(x)
        else:
            from .generation import Generator
            model = Generator(paths, device, bf16)
            y = model.sample([args.prompt], seed=args.seed, steps=args.steps, cfg=args.cfg)
    if not torch.isfinite(y).all():
        raise FloatingPointError("The output contains non-finite values")
    save_rgba(y[0], args.output)
    if args.alpha_output:
        from PIL import Image
        args.alpha_output.parent.mkdir(parents=True, exist_ok=True)
        alpha = y[0, 3].clamp(0, 1).mul(255).round().byte().cpu().numpy()
        Image.fromarray(alpha).save(args.alpha_output)
    print("Saved straight-alpha RGBA to", args.output)


if __name__ == "__main__":
    run()
