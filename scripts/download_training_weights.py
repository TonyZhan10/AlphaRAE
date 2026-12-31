"""Download the original K7 RGB initialization and all codec-training model caches."""

import argparse
from pathlib import Path

from huggingface_hub import hf_hub_download
from scripts.download_weights import ROOT, REPO_ID, NOTICES

INITIALIZERS = {'k7': 'training/rgb_k7_init.pt'}
COMMON_MODELS = [
    'training/dinov3/dinov3_vitl16_pretrain_lvd1689m-8aa4cbdd.pth',
    'training/torch/hub/checkpoints/alexnet-owt-7be5be79.pth',
    'training/torch/hub/pyiqa/LPIPS_v0.1_alex-df73285e.pth',
]
TRAINING_NOTICES = ['training/manifest.json', 'training/README.md',
                    'training/LICENSE.Torchvision.txt', 'training/LICENSE.LPIPS.txt',
                    'training/LICENSE.PyIQA.txt']


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--codec', choices=['all', 'k7'], default='all')
    parser.add_argument('--weights-dir', type=Path, default=ROOT / 'weights')
    args = parser.parse_args()
    files = [INITIALIZERS['k7']] + COMMON_MODELS + TRAINING_NOTICES + NOTICES
    args.weights_dir.mkdir(parents=True, exist_ok=True)
    for filename in files:
        print(f'Downloading {filename}', flush=True)
        hf_hub_download(repo_id=REPO_ID, filename=filename, local_dir=args.weights_dir,
                        endpoint='https://huggingface.co', token=False)
    print(f'Training initialization ready in {args.weights_dir.resolve() / "training"}', flush=True)


if __name__ == '__main__':
    main()
