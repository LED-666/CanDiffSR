import random
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import Mock

import numpy as np
import torch
import yaml

from candiffsr.config import REPO_ROOT, CanDiffSRConfig
from candiffsr.data.dataset import DeterministicReplacementSampler, temporary_random_seed
from candiffsr.data.realesrgan import RealESRGAN_degradation, opt_parse
from candiffsr.losses.dinogan import MultiLevelDiscriminatorHead, diff_augment_pair
from candiffsr.model import CanDiffSR
from candiffsr.models import (
    ResidualMLPConditionProjector,
    SpatialConditionPyramid,
    SymmetricCoVA,
    canonical_visual_consistency_loss,
)
from candiffsr.utils.torchvision_compat import ensure_basic_sr_transforms


class ArchitectureTests(unittest.TestCase):
    def test_cova_identity_shape_checks_and_gradient_barrier(self):
        model = SymmetricCoVA(token_dim=12, hidden_dim=16)
        patches = torch.randn(2, 16, 12, requires_grad=True)
        latent = torch.randn(2, 4, 16, 16, requires_grad=True)
        torch.testing.assert_close(model(patches, latent), patches, rtol=0, atol=0)
        with torch.no_grad():
            model.output_projection.weight.fill_(0.05)
        output = model(patches, latent)
        output.sum().backward()
        self.assertIsNotNone(patches.grad)
        self.assertIsNone(latent.grad)
        self.assertGreater(model.modulation.weight.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, "square grid"):
            model(patches[:, :-1], latent)
        with self.assertRaisesRegex(ValueError, "does not match"):
            model(patches, latent[..., :4, :4])

    def test_projector_starts_as_linear_projection(self):
        model = ResidualMLPConditionProjector(input_dim=12, output_dim=6, hidden_dim=16)
        tokens = torch.randn(2, 5, 12)
        torch.testing.assert_close(model(tokens), model.base(tokens), rtol=0, atol=0)
        with torch.no_grad():
            model.alpha.fill_(20)
        expected = model.base(tokens) + 0.25 * model.delta_norm(
            model.up(torch.nn.functional.gelu(model.down(model.norm(tokens))))
        )
        torch.testing.assert_close(model(tokens), expected)

    def test_spatial_pyramid_preserves_expected_down_path_shapes(self):
        pyramid = SpatialConditionPyramid(token_dim=12, hidden_dim=16, output_channels=(4, 8, 12, 16))
        tokens = torch.randn(2, 16, 12)
        features = pyramid(tokens, (32, 24))
        self.assertEqual([tuple(f.shape) for f in features], [(2, 4, 32, 24), (2, 8, 16, 12), (2, 12, 8, 6), (2, 16, 4, 3)])
        self.assertTrue(all(f.count_nonzero() == 0 for f in features))
        with self.assertRaisesRegex(ValueError, "Expected square"):
            pyramid(tokens[:, :-1], (32, 24))

    def test_visual_consistency_detaches_teacher(self):
        student = torch.tensor([[[1.0, 0.0], [0.0, 1.0]]], requires_grad=True)
        teacher = torch.tensor([[[1.0, 0.0], [1.0, 0.0]]], requires_grad=True)
        loss = canonical_visual_consistency_loss(student, teacher)
        self.assertEqual(loss.item(), 0.5)
        loss.backward()
        self.assertGreater(student.grad.abs().sum().item(), 0)
        self.assertIsNone(teacher.grad)
        with self.assertRaisesRegex(ValueError, "matching"):
            canonical_visual_consistency_loss(student[:, :1], teacher)

    def test_diff_augment_shares_geometry_and_preserves_gradients(self):
        image = torch.randn(2, 3, 12, 17, requires_grad=True)
        with temporary_random_seed(17):
            candidate, anchor = diff_augment_pair(image, image.detach().clone())
        torch.testing.assert_close(candidate, anchor, rtol=0, atol=0)
        with temporary_random_seed(17):
            repeated, _ = diff_augment_pair(image, image.detach())
        torch.testing.assert_close(candidate, repeated, rtol=0, atol=0)
        candidate.square().sum().backward()
        self.assertGreater(image.grad.abs().sum().item(), 0)
        with self.assertRaisesRegex(ValueError, "shapes differ"):
            diff_augment_pair(image, anchor[..., :-1])

    def test_multilevel_discriminator_produces_three_trainable_score_maps(self):
        model = MultiLevelDiscriminatorHead((8, 12, 16))
        features = [torch.randn(2, ch, size, size, requires_grad=True) for ch, size in [(8, 32), (12, 16), (16, 8)]]
        outputs = model(features)
        self.assertEqual(len(outputs), 3)
        self.assertTrue(all(out.ndim == 3 and out.shape[0] == 2 and out.isfinite().all() for out in outputs))
        sum(out.mean() for out in outputs).backward()
        self.assertTrue(all(feat.grad is not None for feat in features))

    def test_forward_encodes_clr_as_vae_dtype(self):
        model = CanDiffSR.__new__(CanDiffSR)
        torch.nn.Module.__init__(model)
        model.cfg = CanDiffSRConfig()
        model.timesteps = torch.tensor([1])
        model.vae = Mock(dtype=torch.float16, config=SimpleNamespace(scaling_factor=1.0))
        model.vae.encoder.disable_adapter.return_value = nullcontext()

        def encode(image):
            self.assertEqual(image.dtype, torch.float16)
            return SimpleNamespace(latent_dist=SimpleNamespace(mean=image, sample=lambda: image))

        model.vae.encode.side_effect = encode
        model.vae.decode.side_effect = lambda image: SimpleNamespace(sample=image)
        model.unet = Mock(dtype=torch.float16)
        model.unet.side_effect = lambda image, *args, **kwargs: SimpleNamespace(sample=torch.zeros_like(image))
        model.dino = Mock()
        model.dino.extract_condition_tokens.return_value = (torch.ones(1, 1, 2), torch.ones(1, 4, 2))
        model.cova = lambda patches, latent: patches
        model.projector = torch.nn.Identity()
        model.spatial_conditioner = lambda patches, shape: []
        lq = torch.ones(1, 3, 4, 4, dtype=torch.float32)
        outputs = model(lq, lq * 0.25)
        self.assertEqual(model.vae.encode.call_count, 2)
        torch.testing.assert_close(outputs["mu_clr"], torch.full_like(lq, 0.25, dtype=torch.float16))


class DegradationTests(unittest.TestCase):
    def test_safe_yaml_and_basic_sr_compatibility(self):
        from importlib import import_module

        legacy = import_module("torchvision.transforms.functional_tensor")
        if ensure_basic_sr_transforms():
            self.assertIs(legacy, import_module("torchvision.transforms.functional"))
        cfg = opt_parse(REPO_ROOT / "configs/degradation.yaml")
        self.assertIn("kernel_info", cfg)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder, "unsafe.yaml")
            path.write_text("!!python/tuple [1, 2]")
            with self.assertRaises(yaml.constructor.ConstructorError):
                opt_parse(path)

    def test_clean_lr_is_scale_matched_and_rng_free(self):
        hr = torch.rand(1, 3, 21, 29)
        expected = torch.nn.functional.interpolate(
            hr, size=(5, 7), mode="bicubic", align_corners=False, antialias=True,
        )
        state = torch.get_rng_state()
        small = RealESRGAN_degradation.build_clean_lr(hr, resize_bak=False)
        torch.testing.assert_close(small, expected.clamp(0, 1), rtol=0, atol=0)
        full = RealESRGAN_degradation.build_clean_lr(hr, resize_bak=True)
        self.assertEqual(full.shape, hr.shape)
        self.assertTrue(torch.equal(state, torch.get_rng_state()))
        self.assertTrue((full >= 0).all() and (full <= 1).all())

    def test_online_degradation_and_clean_lr_share_augmentation(self):
        raw = np.random.default_rng(1).random((192, 192, 3), dtype=np.float32)
        degradation = RealESRGAN_degradation(str(REPO_ROOT / "configs/degradation.yaml"))
        with temporary_random_seed(243):
            hr, lq, clr = degradation.degrade_process(raw.copy(), resize_bak=True, return_clean_lr=True)
            after = (random.random(), np.random.rand(), torch.rand(1).item())
        with temporary_random_seed(243):
            repeated_hr, repeated_lq = degradation.degrade_process(raw.copy(), resize_bak=True)
            repeated_after = (random.random(), np.random.rand(), torch.rand(1).item())
        torch.testing.assert_close(hr, repeated_hr, rtol=0, atol=0)
        torch.testing.assert_close(lq, repeated_lq, rtol=0, atol=0)
        torch.testing.assert_close(clr, degradation.build_clean_lr(hr), rtol=0, atol=0)
        self.assertEqual(after, repeated_after)

    def test_replacement_sampler_resume(self):
        full = list(DeterministicReplacementSampler(17, start_position=0, num_samples=34, seed=123))
        resumed = list(DeterministicReplacementSampler(17, start_position=11, num_samples=23, seed=123))
        changed = list(DeterministicReplacementSampler(17, start_position=0, num_samples=34, seed=321))
        self.assertEqual(full[11:], resumed)
        self.assertNotEqual(full, changed)
        self.assertTrue(all(0 <= index < 17 for index, _ in full))
        self.assertEqual([position for _, position in full], list(range(34)))
