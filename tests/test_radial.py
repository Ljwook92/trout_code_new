import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np
import pandas as pd
from PIL import Image
import torch
import trout_radial as tr


class TestRadial(unittest.TestCase):
    def test_focus(self):
        y, x = np.indices((256, 256))
        radius = np.hypot(x - 105, y - 123)
        im = Image.fromarray((125 + 100 * np.cos(radius * 0.55)).astype("uint8")).convert("RGB")
        c, features = tr.radial(im)
        np.testing.assert_allclose(c, [105, 123], atol=3)
        self.assertEqual(features.shape, (41,))
        self.assertGreater(features[1], 0.5)
        self.assertEqual(tr.radial(Image.new("RGB", (128, 128)))[1][0], 0)

    def test_bypass(self):
        x = torch.arange(3)
        pred = tr.gated(x, lambda x: torch.tensor([1, 0, 1]), lambda items: items + 2)
        np.testing.assert_array_equal(pred, [5, 3, 5])
        tr.gated(x, lambda x: torch.ones_like(x), lambda _: self.fail("age on bad"))

    def test_split_and_heads(self):
        torch.set_num_threads(1)
        df = pd.DataFrame({"fish_key": np.repeat(np.arange(120), 2)})
        df["target"] = df.fish_key % 6
        df = tr.partition(df, 100)
        self.assertTrue(df.groupby("fish_key").split.nunique().eq(1).all())
        self.assertEqual(df.split.nunique(), 3)
        df = df[df.split != "test"].reset_index(drop=True)
        visual = tr.pool(torch.randn(len(df), 17, 8), torch.full((len(df), 2), 0.5))
        x = torch.cat([visual, torch.randn(len(df), 41)], 1)
        with TemporaryDirectory() as tmp:
            for task in ["quality", "age"]:
                tr.fit(x, df, task, 1, "cpu", Path(tmp))
            final = tr.gated(x, tr.load_head(Path(tmp), "quality"), tr.load_head(Path(tmp), "age"))
            self.assertTrue(((final >= 0) & (final <= 5)).all())


if __name__ == "__main__":
    unittest.main()
