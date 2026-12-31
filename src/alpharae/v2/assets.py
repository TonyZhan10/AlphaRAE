"""Pinned upstream assets and SHA-256 checked AlphaRAE adapters."""
import hashlib
import json
from pathlib import Path

from huggingface_hub import hf_hub_download

from alpharae.runtime import ROOT

CONFIG = ROOT / "configs" / "v2"
CODECS = json.loads((CONFIG / "codecs.json").read_text())
TEXT = json.loads((CONFIG / "text.json").read_text())


def fetch(item, root, offline, *, bundle=None):
    repo = (bundle or item)["repo"]
    revision = (bundle or item).get("revision", "main")
    name = item["file"]
    folder = Path(root).expanduser() / repo
    path = folder / name
    if not path.is_file():
        if offline:
            raise FileNotFoundError(f"Offline mode requires {path}")
        hf_hub_download(repo, filename=name, revision=revision, local_dir=folder,
                        endpoint="https://huggingface.co", token=False)
    if "sha256" in item:
        digest = hashlib.sha256()
        with path.open("rb") as f:
            for chunk in iter(lambda: f.read(8 << 20), b""):
                digest.update(chunk)
        if path.stat().st_size != item["bytes"] or digest.hexdigest() != item["sha256"]:
            raise ValueError(f"Unexpected content in {path}. Check the file or download it again.")
    return path


def codec_paths(name, root, offline=False, *, decoder_only=False, from_rgb=False):
    record = CODECS["models"][name]
    paths = {
        "decoder": fetch(record["decoder"], root, offline),
    }
    if not from_rgb:
        paths["adapter"] = fetch(record["adapter"], root, offline, bundle=CODECS)
    if not decoder_only:
        paths["encoder"] = fetch(CODECS["encoder"], root, offline)
        paths["statistics"] = fetch(record["statistics"], root, offline)
    return paths


def generation_paths(root, offline=False):
    if CODECS["models"][TEXT["codec"]]["adapter"]["sha256"] != TEXT["codec_sha256"]:
        raise ValueError("The text adapter requires the matching K7 General codec")
    paths = codec_paths(TEXT["codec"], root, offline, decoder_only=True)
    paths["dora"] = fetch(TEXT["adapter"], root, offline, bundle=TEXT)
    paths["base"] = fetch(TEXT["base"], root, offline)
    enc = TEXT["encoder"]
    paths["qwen"] = fetch(enc, root, offline).parent
    for item in TEXT["tokenizer_files"]:
        fetch(item, root, offline, bundle=enc)
    return paths
