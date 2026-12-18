import csv
import json
import os
import subprocess
import sys
import tempfile
import unittest
from contextlib import redirect_stdout
from io import StringIO
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import yaml
from PIL import Image

from candiffsr.config import REPO_ROOT
from scripts import check_setup, evaluate


def run_script(script, *args, cwd=REPO_ROOT, ok=True):
    env = {**os.environ, "CUDA_VISIBLE_DEVICES": "", "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1",
           "OMP_NUM_THREADS": "1", "MKL_NUM_THREADS": "1"}
    result = subprocess.run(
        [sys.executable, str(REPO_ROOT / script), *map(str, args)],
        cwd=cwd, env=env, capture_output=True, text=True, timeout=75,
    )
    if (result.returncode == 0) != ok:
        raise AssertionError(f"{script} returned {result.returncode}\n{result.stdout[-1200:]}\n{result.stderr[-1200:]}")
    return result


class ScriptTests(unittest.TestCase):
    def test_help_from_another_directory(self):
        with tempfile.TemporaryDirectory() as folder:
            for script in [
                "train_candiffsr.py", "test_candiffsr.py", "scripts/check_setup.py", "scripts/evaluate.py",
                "scripts/export_checkpoint.py", "scripts/model_info.py", "scripts/prepare_data.py",
            ]:
                with self.subTest(script=script):
                    self.assertIn("usage:", run_script(script, "--help", cwd=folder).stdout)

    def test_prepare_data_sorted_relative_paths(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder, "hr")
            (root / "patches").mkdir(parents=True)
            Image.new("RGB", (12, 12)).save(root / "z.tif")
            Image.new("RGB", (12, 12)).save(root / "patches/a.JPG")
            (root / "ignored.txt").touch()
            result = run_script("scripts/prepare_data.py", "--input_dir", "hr", "--output", "lists/hr.txt", cwd=folder)
            self.assertIn("Wrote 2", result.stdout)
            self.assertEqual(Path(folder, "lists/hr.txt").read_text(), "patches/a.JPG\nz.tif\n")

    def test_model_info_and_preflight_cwd(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "candiffsr.pt")
            torch.save({
                "format_version": 1, "model_config": {"name": "CanDiffSR"}, "step": 45, "seed": 123,
                "weights": {"unet": {"lora": torch.ones(3)}}, "unet_lora_targets": ["conv"], "metadata": {},
            }, path)
            result = run_script("scripts/model_info.py", "--checkpoint", path.name, cwd=folder)
            info = json.loads(result.stdout)
            self.assertEqual((info["step"], info["total_adapted_params"]), (45, 3))
            result = run_script("scripts/check_setup.py", "--allow-missing-weights", "--checkpoint", path.name,
                                cwd=folder)
            for text in ("Model config | OK", "torchvision shim | OK", "Checkpoint candiffsr.pt | OK", "3 adapted params"):
                self.assertIn(text, result.stdout)
            args = ("--checkpoint", "missing-candiffsr-checkpoint.pt")
            self.assertIn("| Adapted checkpoint | FAIL", run_script("scripts/check_setup.py", *args, cwd=folder,
                                                                    ok=False).stdout)
            result = run_script("scripts/check_setup.py", *args, "--allow-missing-weights", cwd=folder)
            self.assertIn("| Adapted checkpoint | WARN", result.stdout)
            path.write_text("invalid checkpoint")
            result = run_script("scripts/check_setup.py", "--allow-missing-weights", "--checkpoint", path.name,
                                cwd=folder, ok=False)
            self.assertIn("| Checkpoint candiffsr.pt | FAIL", result.stdout)

    def test_inference_collisions_skips_and_invalid_flags(self):
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sr = root / "sr"
            src = root / "lr"
            src.mkdir()
            sr.mkdir()
            Image.new("RGB", (128, 128)).save(src / "foo.png")
            Image.new("RGB", (128, 128)).save(src / "foo.jpg")
            args = ("--input_image", src, "--output_dir", sr, "--device", "cpu")
            self.assertIn("collision", run_script("test_candiffsr.py", *args, ok=False).stderr)
            (src / "foo.jpg").unlink()
            Image.new("RGB", (512, 512)).save(sr / "foo.png")
            self.assertIn("Processed 0, skipped 1", run_script("test_candiffsr.py", *args).stdout)
            self.assertIn("multiple of 4", run_script("test_candiffsr.py", *args, "--tile_overlap", "7", ok=False).stderr)
            self.assertIn("requires a CUDA", run_script("test_candiffsr.py", *args, "--precision", "fp16", ok=False).stderr)

    def test_training_preflight_warns_for_uncached_lpips(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            for component in ("unet", "vae"):
                model_dir = root / "sd21" / component
                model_dir.mkdir(parents=True)
                (model_dir / "config.json").write_text("{}")
                (model_dir / "diffusion_pytorch_model.safetensors").touch()
            (root / "dino.pth").touch()
            (root / "hr.txt").write_text("train.png\n")
            config = root / "train.yaml"
            config.write_text(yaml.safe_dump({
                "pretrained_model_path": str(root / "sd21"),
                "dinov3_convnext_weights": str(root / "dino.pth"),
                "dataset_txt_paths": str(root / "hr.txt"),
            }))
            output = StringIO()
            args = ["check_setup.py", "--mode", "train", "--config", str(config)]
            with (
                patch.dict(os.environ, {"TORCH_HOME": str(root / "torch")}),
                patch.object(sys, "argv", args),
                patch.object(check_setup, "check_environment", return_value=torch),
                redirect_stdout(output),
            ):
                self.assertEqual(check_setup.main(), 0)
            self.assertIn("| VGG16 LPIPS cache | WARN |", output.getvalue())
            self.assertIn("LPIPS downloads VGG16 on first use", output.getvalue())


class EvaluationTests(unittest.TestCase):
    def test_rgb_y_reports_and_infinity(self):
        with tempfile.TemporaryDirectory() as folder:
            sr_dir, gt_dir = (Path(folder, name) for name in ("sr", "gt"))
            sr_dir.mkdir()
            gt_dir.mkdir()
            red = np.zeros((17, 19, 3), dtype=np.uint8)
            red[1:-1, 1:-1, 0] = 40
            black = np.zeros_like(red)
            for directory, pixels in [(sr_dir, red), (gt_dir, black)]:
                Image.fromarray(pixels).save(directory / "im1.png")
                Image.fromarray(black).save(directory / "im2.png")
            for y in (False, True):
                with self.subTest(y=y):
                    result = run_script(
                        "scripts/evaluate.py", "--sr_dir", "sr", "--gt_dir", "gt", "--device", "cpu",
                        "--crop_border", "1", "--output_json", "report/out.json", "--output_csv", "report/out.csv",
                        *(["--test_y_channel"] if y else []), cwd=folder,
                    )
                    self.assertIn("| PSNR | inf |", result.stdout)
                    report = json.loads(Path(folder, "report/out.json").read_text())
                    self.assertEqual(report["sr_count"], 2)
                    self.assertEqual(report["summary"]["psnr"], "inf")
                    different, same = report["images"]
                    delta = 40 * 65.481 / 255 if y else 40 / np.sqrt(3)
                    self.assertAlmostEqual(different["psnr"], 20 * np.log10(255 / delta), places=5)
                    self.assertLess(different["ssim"], 1)
                    self.assertEqual(same["ssim"], 1)
                    with Path(folder, "report/out.csv").open(newline="") as handle:
                        self.assertEqual([row["scope"] for row in csv.DictReader(handle)], ["image", "image", "summary"])

    def test_paired_metrics_require_matching_stems_and_size(self):
        with tempfile.TemporaryDirectory() as folder:
            sr, gt = (Path(folder, name) for name in ("sr", "gt"))
            sr.mkdir()
            gt.mkdir()
            Image.new("RGB", (16, 16)).save(sr / "tile.png")
            Image.new("RGB", (16, 16)).save(gt / "other.png")
            args = SimpleNamespace(sr_dir=sr, gt_dir=gt, metrics=["psnr"], crop_border=0,
                                   test_y_channel=False, device="cpu")
            with self.assertRaisesRegex(ValueError, "Missing HR matches"):
                evaluate.evaluate(args)
            Image.new("RGB", (16, 20)).save(gt / "tile.png")
            with self.assertRaisesRegex(ValueError, "dimensions differ"):
                evaluate.evaluate(args)

    def test_no_reference_metrics_and_missing_dependency_guidance(self):
        import torch

        with tempfile.TemporaryDirectory() as folder:
            sr = Path(folder)
            Image.new("RGB", (24, 24)).save(sr / "tile.png")
            args = SimpleNamespace(sr_dir=sr, gt_dir=None, metrics=["niqe", "musiq"], crop_border=0,
                                   test_y_channel=False, device="cpu")
            pyiqa = SimpleNamespace(create_metric=lambda name, device: lambda image: torch.tensor(0.5))
            with patch.object(evaluate, "import_module", return_value=pyiqa):
                self.assertEqual(evaluate.evaluate(args)["summary"], {"niqe": 0.5, "musiq": 0.5})
            with patch.object(evaluate, "import_module", side_effect=ModuleNotFoundError("pyiqa")):
                with self.assertRaisesRegex(ValueError, "pip install pyiqa"):
                    evaluate.evaluate(args)

    def test_fid_uses_both_complete_folders_without_pairing(self):
        with tempfile.TemporaryDirectory() as folder:
            sr, gt = (Path(folder, name) for name in ("sr", "gt"))
            sr.mkdir()
            gt.mkdir()
            for directory, count in [(sr, 2), (gt, 3)]:
                for index in range(count):
                    Image.new("RGB", (27, 22)).save(directory / f"{directory.name}{index}.png")

            def fake_fid(sr_dir, gt_dir, **kwargs):
                for directory, count in [(sr_dir, 2), (gt_dir, 3)]:
                    files = list(Path(directory).glob("*.png"))
                    self.assertEqual(len(files), count)
                    with Image.open(files[0]) as image:
                        self.assertEqual(image.size, (25, 20))
                return 32.125

            args = SimpleNamespace(sr_dir=sr, gt_dir=gt, metrics=["fid"], crop_border=1,
                                   test_y_channel=False, device="cpu")
            pyiqa = SimpleNamespace(create_metric=lambda name, device: fake_fid)
            with patch.object(evaluate, "import_module", return_value=pyiqa):
                result = evaluate.evaluate(args)
            self.assertEqual(result["summary"], {"fid": 32.125})
            self.assertEqual(result["images"], [])
