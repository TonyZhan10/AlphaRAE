"""Offline contract and arithmetic checks, with no checkpoint downloads."""
import hashlib
from pathlib import Path
import tempfile
import unittest
from types import SimpleNamespace

from PIL import Image
import torch

from alpharae.v2.assets import CODECS, TEXT, fetch
from alpharae.v2.__main__ import _input
from alpharae.v2.objective import background_mse, objective
from alpharae.v2.codec import LayerMix, DualLinear


class FullMTests(unittest.TestCase):
    def test_releases(self):
        models = CODECS["models"]
        self.assertEqual(set(models), {
            f"k{k}-{init}-256" for k in (7, 23) for init in ("imagenet", "general")
        })
        for item in models.values():
            self.assertEqual(item["resolution"], 256)
            self.assertEqual(item["step"], 10800)
            self.assertEqual(item["latent_channels"], 1024)
            self.assertEqual(item["lora_rank"], [128, 64])
        self.assertEqual(TEXT["step"], 5888)
        self.assertEqual(TEXT["codec_sha256"], models["k7-general-256"]["adapter"]["sha256"])

    def test_offline_integrity(self):
        item = dict(repo="org/name", file="weights", bytes=3, sha256=hashlib.sha256(b"abc").hexdigest())
        with tempfile.TemporaryDirectory() as root:
            with self.assertRaises(FileNotFoundError):
                fetch(item, root, True)
            path = Path(root) / item["repo"] / item["file"]
            path.parent.mkdir(parents=True)
            path.write_bytes(b"abc")
            self.assertEqual(fetch(item, root, True), path)
            path.write_bytes(b"bad")
            with self.assertRaises(ValueError):
                fetch(item, root, True)

    def test_rgb_input(self):
        with tempfile.TemporaryDirectory() as root:
            path = Path(root) / "sample.png"
            Image.new("RGB", (16, 16), "white").save(path)
            x = _input(path, "cpu", 16)
            self.assertEqual(x.shape, (1, 4, 16, 16))
            torch.testing.assert_close(x, torch.ones_like(x))

    def test_layer_and_decoder_branches(self):
        taps = [torch.randn(4, 3, 5) for _ in range(7)]
        expected = torch.stack(taps).mean(0) + taps[-1].mean(1, keepdim=True)
        actual = torch.cat(LayerMix(7)(taps))
        torch.testing.assert_close(actual, expected)
        projection = DualLinear(torch.nn.Linear(5, 3))
        torch.testing.assert_close(projection(actual), projection.base(actual))

    def test_nine_backgrounds(self):
        rgb, target = torch.rand(2, 2, 3, 9, 9)
        alpha, gt = torch.rand(2, 2, 1, 9, 9)
        table = background_mse(rgb, alpha, target, gt)
        expected = []
        for bg in ([128 / 255] * 3, [0] * 3, [1] * 3, [1, 0, 0], [0, 1, 0],
                   [0, 0, 1], [1, 1, 0], [0, 1, 1], [1, 0, 1]):
            b = torch.tensor(bg).view(1, 3, 1, 1)
            a = alpha * rgb + (1 - alpha) * b
            ref = gt * target + (1 - gt) * b
            expected.append((a - ref).square().mean((1, 2, 3)))
        torch.testing.assert_close(table, torch.stack(expected, dim=1))

    def test_finite_gradients(self):
        inputs = torch.rand(2, 4, 12, 12)
        inputs[0, 3] = 0
        outputs = (torch.randn(2, 3, 12, 12, requires_grad=True),
                   torch.randn(2, 3, 12, 12, requires_grad=True),
                   torch.randn(2, 4, 7, requires_grad=True))
        loss, _ = objective(inputs, *outputs, SimpleNamespace(mu=0., sd=1.), None)
        loss.backward()
        self.assertTrue(torch.isfinite(loss))
        for out in outputs:
            self.assertTrue(torch.isfinite(out.grad).all())


if __name__ == "__main__":
    unittest.main()
