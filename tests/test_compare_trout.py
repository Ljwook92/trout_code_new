import contextlib
import io
from pathlib import Path
from types import SimpleNamespace
from tempfile import TemporaryDirectory
import unittest

import pandas as pd
from PIL import Image
import torch

import compare_trout as c


class ComparisonTests(unittest.TestCase):
    def test_no_holdout_in_ssl(self):
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            sample = root / "u"
            sample.touch()
            master = pd.DataFrame(
                {
                    "fish_key": list("abcdabce"),
                    "quality": ["readable"] * 3 + ["bad"] + ["unknown"] * 4,
                    "class": ["1+"] * 3 + ["bad"] + ["unknown"] * 4,
                    "image_id": range(8),
                    "pixel_sha256": range(8),
                    "relative_path": list("0123u56v"),
                    "status": "included",
                    "river": "CU",
                }
            )
            (root / "v").touch()
            df = master.iloc[:4].copy()
            df["target"] = [1, 1, 1, 5]
            manifest = df.assign(split=["train", "validation", "test", "train"])
            _, ssl = c.cohort(df, master, manifest, root)
            self.assertEqual(set(ssl.image_id), {0, 4, 7})
            master.loc[7, "pixel_sha256"] = 1
            with self.assertRaises(ValueError):
                c.cohort(df, master, manifest, root)

    def test_ntxent(self):
        z = torch.eye(5)
        self.assertLess(c.ntxent(torch.cat([z, z])), c.ntxent(torch.cat([z, z.roll(1, 0)])))

    def test_resnet_checkpoint(self):
        try:
            import torchvision
        except ImportError:
            self.skipTest("Needs torchvision")
        with TemporaryDirectory() as tmp:
            root = Path(tmp)
            img = root / "image.png"
            Image.new("RGB", (64, 64), "red").save(img)
            df = pd.DataFrame({"path": [img] * 3})
            args = SimpleNamespace(ssl_batch=4, workers=0, seed=7, ssl_epochs=1)
            a = c.pretrain(df, args, root, "cpu", False)
            b = c.pretrain(df, args, root, "cpu", False)
            self.assertTrue(torch.equal(a.conv1.weight, b.conv1.weight))

    def test_replay_and_four_arms(self):
        with TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root = Path(tmp)
            dev = pd.DataFrame(
                {
                    "target": list(range(6)) * 4,
                    "image_id": range(24),
                    "fish_key": range(24),
                    "source": "original",
                    "class": "synthetic",
                    "river": "CU",
                    "split": ["train"] * 12 + ["validation"] * 12,
                }
            )
            matrices = c.features(torch.randn(24, 512), torch.randn(24, 3497))
            self.assertEqual([x.shape[1] for x in matrices], [3497, 512, 896, 4009])
            for i, name in enumerate(c.MODELS):
                folder = root / name
                folder.mkdir()
                if i == 0:
                    for task in ["quality", "age"]:
                        c.v1.fit(matrices[0], dev, task, 1, "cpu", root)
                else:
                    c.v1.fit(matrices[i], dev, "age", 1, "cpu", folder, c.head)
            val = dev.iloc[12:]
            xs = [x[12:] for x in matrices]
            c.v1.evaluate(xs[0], val, root, "validation")
            c.compare(val, xs, root, root, "validation")
            paired = pd.read_csv(root / "validation_paired.csv")
            for name in c.MODELS:
                self.assertTrue(paired[name].eq(5).equals(paired[c.MODELS[0]].eq(5)))
            (root / "validation_predictions.csv").write_text(
                "image_id,final_pred\n" + "".join(f"{i},invalid\n" for i in range(12, 24))
            )
            with self.assertRaises(ValueError):
                c.compare(val, xs, root, root, "validation")
