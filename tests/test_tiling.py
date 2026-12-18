import unittest

import numpy as np
import torch
from PIL import Image

from candiffsr.utils.tiling import restore_tiled
from test_candiffsr import prepare_lq, restore_tiled_image


class TilingTests(unittest.TestCase):
    def test_upsampled_identity_exact_across_sizes(self):
        for height, width in [(512, 512), (95, 201), (1, 3), (471, 771), (607, 589)]:
            with self.subTest(shape=(height, width)):
                image = torch.randn(1, 3, height, width)
                for overlap in (0, 64, 268):
                    restored = restore_tiled(image, lambda tile: tile, tile_overlap=overlap)
                    self.assertTrue(torch.equal(restored, image))

    def test_native_affine_restorer_exact_across_sizes(self):
        def restore(tile):
            self.assertEqual(tile.shape[-2:], (128, 128))
            return (tile * 0.25 + 0.125).repeat_interleave(4, -1).repeat_interleave(4, -2)

        for height, width in [(128, 128), (3, 1), (121, 119), (147, 137), (513, 131)]:
            with self.subTest(shape=(height, width)):
                image = torch.randn(1, 3, height, width)
                expected = (image * 0.25 + 0.125).repeat_interleave(4, -1).repeat_interleave(4, -2)
                for overlap in (0, 64, 268):
                    output = restore_tiled(image, restore, input_mode="native", tile_overlap=overlap)
                    self.assertTrue(torch.equal(output, expected))

    def test_feathers_distinct_predictions_across_overlap(self):
        image = torch.zeros(1, 1, 512, 960)
        levels = iter([0.0, 1.0])
        restored = restore_tiled(image, lambda tile: torch.full_like(tile, next(levels)))
        row = restored[0, 0, 256]
        torch.testing.assert_close(row[:448], torch.zeros(448))
        torch.testing.assert_close(row[448:512], torch.arange(1, 65) / 65)
        torch.testing.assert_close(row[512:], torch.ones(448))

    def test_rejects_invalid_overlap_and_shape(self):
        image = torch.zeros(1, 3, 2, 2)
        for overlap in (-4, 3, 512):
            with self.subTest(overlap=overlap), self.assertRaisesRegex(ValueError, "multiple of 4"):
                restore_tiled(image, lambda tile: tile, tile_overlap=overlap)
        with self.assertRaisesRegex(ValueError, "512x512 output"):
            restore_tiled(image, lambda tile: image)

    def test_image_protocol_padding_and_nonsquare_output(self):
        cpu = torch.device("cpu")
        image = Image.fromarray(np.random.default_rng(4).integers(0, 256, size=(121, 121, 3), dtype=np.uint8))
        prepared, target_size = prepare_lq(image, "native", allow_pad=True)
        self.assertEqual(prepared.size, (512, 512))
        self.assertEqual(target_size, (484, 484))
        with self.assertRaisesRegex(ValueError, "Expected 128x128"):
            prepare_lq(image, "native", allow_pad=False)
        for mode, input_size, target in [("native", (151, 133), (604, 532)), ("upsampled", (513, 527), (513, 527))]:
            with self.subTest(mode=mode):
                enlarged = image.resize(input_size)
                output = restore_tiled_image(enlarged, lambda tile: tile, input_mode=mode,
                                             tile_overlap=64, device=cpu, align_method="none")
                self.assertEqual(output.size, target)
