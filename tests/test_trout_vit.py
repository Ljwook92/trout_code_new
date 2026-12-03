import json
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import pandas as pd
import torch
from PIL import Image
from transformers import ViTConfig, ViTModel, ViTImageProcessor

from prepare_trout_training_labels import prepare_labels
from evaluate_trout_feature_qwen import predict_gated
from trout_feature_agents import run_workflow
from trout_vit import (MODEL, REVISION, PROTOCOL, ViTFeatures, VitTools,
                       make_head, inspect_vit_bundle, targets, train)
from train_trout_feature_qwen import sha


class VitTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)

    def table(self, image):
        master = pd.DataFrame({"scale_id": [f"s{i}" for i in range(10)],
                              "fish_key": [f"f{i}" for i in range(10)],
                              "path": [str(image)] * 10, "label": [0, 1, 2, 3, 6] * 2})
        manifest = master[["scale_id", "fish_key"]].copy()
        manifest["split"] = ["train"] * 5 + ["validation"] * 5
        return prepare_labels(master, manifest)

    def test_frozen_features_and_trainable_head_only(self):
        model = ViTModel(ViTConfig(hidden_size=24, num_hidden_layers=1, num_attention_heads=3,
                                   intermediate_size=48, image_size=32, patch_size=16), add_pooling_layer=False)
        encoder = ViTFeatures(model)
        encoder.train()
        features = encoder(torch.randn(2, 3, 32, 32))
        self.assertEqual(tuple(features.shape), (2, 24))
        self.assertFalse(features.requires_grad)
        self.assertFalse(model.training)
        head = make_head(24, 4)
        loss = torch.nn.functional.cross_entropy(head(features), torch.tensor([0, 3]))
        loss.backward()
        self.assertTrue(any(p.grad is not None for p in head.parameters()))
        self.assertTrue(all(p.grad is None for p in model.parameters()))
        self.assertEqual(tuple(encoder(torch.randn(1, 3, 64, 64), highres=True).shape), (1, 24))

    def test_targets_quality_and_age_are_not_confused(self):
        frame = pd.DataFrame({"quality_gt": ["readable", "bad"], "age4": [0, 3]})
        self.assertEqual(targets(frame, "quality").tolist(), [0, 1])
        self.assertEqual(targets(frame, "age").tolist(), [0, 3])

    def test_training_dry_run_never_downloads_and_uses_no_test(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image = root / "scale.png"
            Image.new("RGB", (32, 32)).save(image)
            labels = root / "labels.csv"
            self.table(image).to_csv(labels, index=False)
            with patch("transformers.ViTModel.from_pretrained", side_effect=AssertionError("download")):
                train(SimpleNamespace(labels=labels, task="age", dry_run=True, out=root / "unused"))
            self.assertFalse((root / "unused").exists())

    def test_packaged_vit_loads_without_qwen_and_bad_stops_age(self):
        from train_trout_feature_qwen import expert_rows
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            image_path = root / "scale.png"
            image = Image.new("RGB", (37, 51), "white")
            image.save(image_path)
            table = self.table(image_path)
            labels = root / "labels.csv"
            table.to_csv(labels, index=False)
            runs, configs = {}, {}
            # Tiny randomly initialized encoder fixture, not a pretrained performance test.
            backbone = ViTModel(ViTConfig(hidden_size=384, num_hidden_layers=1, num_attention_heads=6,
                intermediate_size=384, image_size=224, patch_size=16), add_pooling_layer=False)
            for task in ["quality", "age"]:
                folder = root / task
                backbone.save_pretrained(folder / "encoder", safe_serialization=True)
                ViTImageProcessor(size={"height": 224, "width": 224}).save_pretrained(folder / "encoder")
                config = {"protocol": PROTOCOL, "task": task, "model": MODEL, "revision": REVISION,
                          "labels_sha256": sha(labels), "feature_dim": 384, "qwen_used": False,
                          "encoder_frozen": True}
                (folder / "training_config.json").write_text(json.dumps(config))
                (folder / "selection.json").write_text('{"epoch":1}')
                a, b = expert_rows(table, task)
                pd.concat([a, b]).to_csv(folder / "used_rows.csv", index=False)
                head = make_head(384, 2 if task == "quality" else 4)
                for p in head.parameters():
                    p.data.zero_()
                head[-1].bias.data[1 if task == "quality" else 2] = 10
                torch.save(head.state_dict(), folder / "head.pt")
                configs[task], _ = inspect_vit_bundle(folder, task, table, sha(labels))
                runs[task] = folder
            with self.assertRaises(ValueError):
                inspect_vit_bundle(runs["quality"], "age", table, sha(labels))
            with self.assertRaises(ValueError):
                inspect_vit_bundle(runs["quality"], "quality", table, "wrong GT")
            tools = VitTools(runs, configs, device="cpu")
            with patch.object(tools.heads["age"], "forward", side_effect=AssertionError("bad must not predict age")):
                quality, age, skipped = predict_gated(image, tools.predict)
                self.assertEqual(quality[0], 1)
                self.assertEqual(age[0], -1)
                self.assertTrue(skipped)
                result = run_workflow(tools, image, {"quality_margin": .05, "age_margin": .05,
                    "max_calls": 8, "contrast": 1.2, "highres_size": 0})
                self.assertEqual(result["status"], "bad")
                self.assertEqual(result["age_prediction"], -1)
                self.assertEqual(len(result["traces"]), 2)
            scores = tools.inspect(image, "age", "full_frame_highres", {"highres_size": 448})
            self.assertEqual(scores["prediction"], 2)
            self.assertTrue(scores["outside_training_resolution"])
            self.assertEqual(scores["classifier_forward_calls"], 1)

    def test_train_smoke_saves_reloadable_bundle_without_qwen_or_downloads(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            path = root / "scale.png"
            Image.new("RGB", (37, 51), "white").save(path)
            table = self.table(path)
            labels = root / "labels.csv"
            table.to_csv(labels, index=False)
            args = SimpleNamespace(labels=labels, out=root / "trained", task="age", dry_run=False,
                epochs=2, patience=2, lr=1e-3, batch_size=2, seed=100, class_balanced=True, command="train")
            backbone = ViTModel(ViTConfig(hidden_size=384, num_hidden_layers=1, num_attention_heads=6,
                intermediate_size=384, image_size=224, patch_size=16), add_pooling_layer=False)
            with patch("transformers.ViTModel.from_pretrained", return_value=backbone), patch(
                    "transformers.AutoImageProcessor.from_pretrained", return_value=ViTImageProcessor()):
                train(args, device="cpu")
            cfg, _ = inspect_vit_bundle(args.out, "age", table, sha(labels))
            self.assertFalse(cfg["qwen_used"])
            self.assertTrue(cfg["encoder_frozen"])
            self.assertEqual(len(pd.read_csv(args.out / "history.csv")), 2)
            self.assertEqual(set(pd.read_csv(args.out / "used_rows.csv")["split"]), {"train", "validation"})
            loaded = VitTools({"age": args.out}, {"age": cfg}, device="cpu")
            pred, _, error = loaded.predict(Image.new("RGB", (32, 32)), "age")
            self.assertIn(pred, range(4))
            self.assertIsNone(error)


if __name__ == "__main__":
    unittest.main()
