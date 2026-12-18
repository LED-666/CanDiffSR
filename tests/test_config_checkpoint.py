import os
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch

from candiffsr.checkpoint import (
    checkpoint_info,
    file_sha256,
    load_checkpoint,
    save_inference_checkpoint,
    save_training_checkpoint,
)
from candiffsr.config import REPO_ROOT, CanDiffSRConfig, load_config, resolve_path
from candiffsr.utils.amp import capture_rng_state
from tests.test_scripts import run_script


class ConfigTests(unittest.TestCase):
    def test_defaults_and_override(self):
        cfg = load_config("configs/train.yaml", {"seed": 41, "max_train_steps": None})
        self.assertEqual(cfg.seed, 41)
        self.assertEqual(cfg.max_train_steps, 100_000)
        self.assertEqual(cfg.resolution, 512)
        self.assertEqual(cfg.to_dict()["dino_image_size"], 256)

    def test_rejects_unknown_keys_and_non_mapping(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "config.yaml")
            for content, error in [("mistyped: 10", "mistyped"), ("[]", "YAML mapping"), ("false", "YAML mapping")]:
                with self.subTest(content=content):
                    path.write_text(content)
                    with self.assertRaisesRegex(ValueError, error):
                        load_config(path)
        with self.assertRaisesRegex(ValueError, "mistyped"):
            load_config(overrides={"mistyped": 123})

    def test_cwd_precedence_and_repo_fallback(self):
        original = Path.cwd()
        with tempfile.TemporaryDirectory() as folder:
            try:
                os.chdir(folder)
                self.assertEqual(resolve_path("configs/train.yaml"), str(REPO_ROOT / "configs/train.yaml"))
                self.assertEqual(load_config("configs/train.yaml").seed, 123)
                Path("configs").mkdir()
                Path("configs/train.yaml").write_text("seed: 9\n")
                self.assertEqual(load_config("configs/train.yaml").seed, 9)
                self.assertEqual(resolve_path(Path("configs/train.yaml")), str(Path(folder, "configs/train.yaml")))
            finally:
                os.chdir(original)


class SmallModel(torch.nn.Linear):
    cfg = CanDiffSRConfig(seed=57)
    unet_lora_targets = ["linear"]

    def export_weights(self):
        return {"unet": self.state_dict()}

    def trainable_state_dict(self):
        return self.state_dict()


class CheckpointTests(unittest.TestCase):
    def assertWeightsEqual(self, state, expected):
        self.assertEqual(state.keys(), expected.keys())
        for group in expected:
            self.assertEqual(state[group].keys(), expected[group].keys())
            for name, tensor in expected[group].items():
                torch.testing.assert_close(state[group][name], tensor, rtol=0, atol=0)

    def test_training_and_inference_roundtrip(self):
        model = SmallModel(3, 2)
        optimizer = torch.optim.AdamW(model.parameters())
        model(torch.ones(1, 3)).sum().backward()
        optimizer.step()
        with tempfile.TemporaryDirectory() as folder:
            train_path = Path(folder, "last.pt")
            infer_path = Path(folder, "candiffsr.pt")
            save_training_checkpoint(
                model, model, optimizer, optimizer, capture_rng_state(), train_path, step=19,
                discriminator_steps=6, next_sampler_position=76,
            )
            save_inference_checkpoint(model, infer_path, step=19, seed=57)
            for path in [train_path, infer_path]:
                with self.subTest(checkpoint=path.name), patch("torch.load", wraps=torch.load) as loader:
                    state = load_checkpoint(path)
                    self.assertTrue(loader.call_args.kwargs["weights_only"])
                    self.assertEqual((state["step"], state["seed"]), (19, 57))
                    self.assertEqual(state["model_config"]["name"], "CanDiffSR")
                    self.assertEqual(state["unet_lora_targets"], ["linear"])
                    self.assertWeightsEqual(state["weights"], model.export_weights())
                    self.assertEqual("optimizer_g" in state, path == train_path)
            self.assertEqual(load_checkpoint(train_path)["next_sampler_position"], 76)
            self.assertIn("torch_cpu", load_checkpoint(train_path)["rng_state"])
            self.assertTrue(load_checkpoint(train_path)["optimizer_g"]["state"])
            exported = Path(folder, "exported.pt")
            run_script("scripts/export_checkpoint.py", "--input", train_path.name, "--output", exported.name, cwd=folder)
            state = load_checkpoint(exported)
            expected = load_checkpoint(infer_path)
            self.assertWeightsEqual(state.pop("weights"), expected.pop("weights"))
            self.assertEqual(state, expected)

    def test_release_export_preserves_weights_and_metadata(self):
        model = SmallModel(3, 2).half()
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "candiffsr.pt")
            exported = Path(folder, "exported.pt")
            save_inference_checkpoint(model, source, step=99, seed=42, metadata={"training_updates": 99})
            digest = file_sha256(source)
            run_script("scripts/export_checkpoint.py", "--input", source.name, "--output", exported.name, cwd=folder)
            state = load_checkpoint(exported)
            self.assertEqual(file_sha256(source), digest)
            self.assertEqual(state["model_config"], load_checkpoint(source)["model_config"])
            self.assertEqual((state["seed"], state["step"], state["unet_lora_targets"]), (42, 99, ["linear"]))
            self.assertEqual(state["metadata"], {"training_updates": 99})
            self.assertWeightsEqual(state["weights"], model.export_weights())

    def test_export_rejects_same_file(self):
        with tempfile.TemporaryDirectory() as folder:
            source = Path(folder, "candiffsr.pt")
            save_inference_checkpoint(SmallModel(3, 2), source, step=19, seed=57)
            digest = file_sha256(source)
            alias = Path(folder, "alias.pt")
            alias.hardlink_to(source)
            for output in (source, alias):
                with self.subTest(output=output.name):
                    error = run_script("scripts/export_checkpoint.py", "--input", source, "--output", output, ok=False)
                    self.assertIn("must differ", error.stderr)
                    self.assertEqual(file_sha256(source), digest)

    def test_rejects_unrecognized_checkpoints(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "candiffsr.pt")
            model = SmallModel(3, 2)
            save_inference_checkpoint(model, path, step=19, seed=57)
            state = load_checkpoint(path)
            for invalid in (model.state_dict(), {**state, "model_config": {"name": "OtherModel"}}):
                torch.save(invalid, path)
                with self.assertRaisesRegex(ValueError, "Unrecognized CanDiffSR checkpoint"):
                    load_checkpoint(path)

    def test_checkpoint_info(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "candiffsr.pt")
            model = SmallModel(3, 2)
            save_inference_checkpoint(model, path, step=19, seed=57)
            info = checkpoint_info(path)
            self.assertEqual(info["model_config"]["name"], "CanDiffSR")
            self.assertEqual(info["step"], 19)
            self.assertFalse(info["has_optimizer_state"])
            self.assertEqual(info["total_adapted_params"], sum(p.numel() for p in model.parameters()))
            self.assertEqual(info["sha256"], file_sha256(path))
