import argparse
import base64
import io
import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch


class RewardTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        from finetuning.verl.configs.reward_func import compute_score
        cls.compute_score = staticmethod(compute_score)

    @staticmethod
    def prediction(label="cat", boxes="<100><100><200><200><score_90>"):
        return (
            f"<|object_ref_start|>{label}<|object_ref_end|>"
            f"<|box_start|>{boxes}<|box_end|>"
        )

    @staticmethod
    def ground_truth(objects):
        return {
            "answer": objects,
            "resized_image_size": [100, 100],
            "reward_name": "box_iou",
            "dataset_name": "synthetic",
        }

    def test_reward_boundaries_and_matching(self):
        normal = self.ground_truth({"cat": {"boxes": [[10, 10, 20, 20]]}})
        empty = self.ground_truth({})
        cases = [
            ("true positive", self.prediction(), normal, 1.18),
            (
                "duplicate",
                self.prediction(boxes="<100><100><200><200><score_90>,<100><100><200><200><score_20>"),
                normal, 1.17,
            ),
            ("wrong class", self.prediction(label="dog"), normal, 0.02),
            ("explicit empty", self.prediction(boxes="None"), empty, 1.0),
            ("invalid", "garbage", empty, 0.0),
            ("malformed", self.prediction(boxes="<abc>"), empty, 0.0),
            ("missing confidence", self.prediction(boxes="<100><100><200><200>"), normal, 1.1),
        ]
        env = {"CONFDET_SEP_LAMBDA": "0.2", "CONFDET_IOU_THRESHOLD": "0.5", "CONFDET_DEFAULT_SCORE": "0.5"}
        with patch.dict(os.environ, env):
            for name, prediction, target, expected in cases:
                with self.subTest(name=name):
                    actual = self.compute_score([prediction], [target])[0]["overall"]
                    self.assertAlmostEqual(actual, expected)

    def test_reward_weight_override(self):
        target = self.ground_truth({"cat": {"boxes": [[10, 10, 20, 20]]}})
        with patch.dict(os.environ, {"CONFDET_SEP_LAMBDA": "0.5", "CONFDET_IOU_THRESHOLD": "0.5"}):
            score = self.compute_score([self.prediction()], [target])[0]["overall"]
        self.assertAlmostEqual(score, 1.45)


class SFTTests(unittest.TestCase):
    def test_unweighted_loss_matches_cross_entropy(self):
        import torch
        from finetuning.train_score import ScoreTrainer
        trainer = object.__new__(ScoreTrainer)
        trainer.score_ids = {2}
        trainer.score_weight = 1
        logits = torch.tensor([[[0.1, 0.2, 0.3], [0.2, 0.5, 0.1], [0.3, 0.4, 0.9]]])
        labels = torch.tensor([[-100, 2, 1]])
        loss = trainer.compute_loss(
            lambda **inputs: SimpleNamespace(logits=logits), {"labels": labels}
        )
        reference = torch.nn.functional.cross_entropy(
            logits[:, :-1].reshape(-1, 3), labels[:, 1:].reshape(-1)
        )
        self.assertTrue(torch.allclose(loss, reference))

    def test_module_freezing_includes_lm_head(self):
        import torch
        from finetuning.train_score import set_model
        model = torch.nn.Module()
        model.visual = torch.nn.Linear(2, 2)
        model.visual.merger = torch.nn.Linear(2, 2)
        model.model = torch.nn.Linear(2, 2)
        model.lm_head = torch.nn.Linear(2, 2)
        args = SimpleNamespace(tune_mm_vision=False, tune_mm_mlp=True, tune_mm_llm=False)
        set_model(args, model)
        self.assertFalse(model.visual.weight.requires_grad)
        self.assertTrue(model.visual.merger.weight.requires_grad)
        self.assertFalse(model.model.weight.requires_grad)
        self.assertFalse(model.lm_head.weight.requires_grad)


class DatasetTests(unittest.TestCase):
    checkpoint = None

    def test_real_processor_with_synthetic_tsv(self):
        if self.checkpoint is None:
            self.skipTest("Pass --checkpoint to test local tokenizer and processor files.")
        from PIL import Image
        from mmengine import Config
        from transformers import AutoConfig, AutoProcessor, AutoTokenizer
        from finetuning.engine.argument import DataArguments
        from finetuning.engine.registry import BUILDER
        from finetuning.train_score import validate_detection_tokens

        tokenizer = AutoTokenizer.from_pretrained(self.checkpoint, use_fast=False, local_files_only=True)
        processor = AutoProcessor.from_pretrained(self.checkpoint, use_fast=False, local_files_only=True)
        config = AutoConfig.from_pretrained(self.checkpoint, local_files_only=True)
        self.assertEqual(len(validate_detection_tokens(tokenizer, config.vocab_size)), 101)
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory(prefix="confdet-training-test-") as temp:
            temp = Path(temp)
            buffer = io.BytesIO()
            Image.new("RGB", (112, 112), (128, 128, 128)).save(buffer, format="PNG")
            (temp / "images.tsv").write_text("0\t" + base64.b64encode(buffer.getvalue()).decode() + "\n")
            annotations = {"boxes": [{"bbox": [11, 11, 56, 56], "phrase": "traffic_light", "score": 90}]}
            (temp / "ann.tsv").write_text("0\t" + json.dumps(annotations) + "\n")
            (temp / "ann.lineidx").write_text("0\n")
            env = {"IMG_TSV": str(temp / "images.tsv"), "ANN_TSV": str(temp / "ann.tsv"), "ANN_LINEIDX": str(temp / "ann.lineidx")}
            with patch.dict(os.environ, env):
                cfg = Config.fromfile(str(root / "finetuning/configs/sft_score.py"))
                data_args = DataArguments()
                data_args.model_type = "qwen2.5vl"
                data_args.image_processor = processor.image_processor
                cfg.train_dataset.data_args = data_args
                cfg.train_dataset.tokenizer = tokenizer
                sft = BUILDER.build(cfg.train_dataset)
                try:
                    item = sft[0]
                    self.assertIn(tokenizer.convert_tokens_to_ids("<score_90>"), item["labels"])
                    cfg.data_collator.tokenizer = tokenizer
                    batch = BUILDER.build(cfg.data_collator)([item])
                    self.assertEqual(batch["input_ids"].shape, batch["labels"].shape)
                finally:
                    for dataset in sft.datasets:
                        for handle in (dataset.img_handle, dataset.ann_handle):
                            if handle is not None:
                                handle.close()
                cfg = Config.fromfile(str(root / "finetuning/configs/grpo.py"))
                dcfg = cfg.train_dataset[0]
                dcfg.tokenizer = tokenizer
                dcfg.processor = processor
                grpo = BUILDER.build(dcfg)
                try:
                    item = grpo[0]
                    self.assertIn("traffic light", item["ground_truth"]["answer"])
                    self.assertEqual(item["input_ids"].shape[0], 4096)
                finally:
                    for handle in (grpo.img_handle, grpo.ann_handle):
                        if handle is not None:
                            handle.close()


if __name__ == "__main__":
    parser = argparse.ArgumentParser(add_help=False)
    parser.add_argument("--checkpoint", type=str)
    args, unittest_args = parser.parse_known_args()
    DatasetTests.checkpoint = args.checkpoint
    unittest.main(argv=[sys.argv[0], *unittest_args])
