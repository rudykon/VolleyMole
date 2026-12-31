"""Regression tests for native preprocessing and empty-mask filtering in the sparse ball expert."""
import unittest

import numpy as np
import torch
from torch import nn

from volleymole.court_perception import CourtPerception, SequenceHeatmaps


class MaskPredictions(nn.Module):
    def forward(self, images):
        b, _, height, width = images.shape
        template = torch.tensor(((120, 280), (90, 180), (40, 40), (40, 40), (.9, .8), (1., -1.)))
        boxes = template[None].expand(b, -1, -1).to(images)
        prototypes = images.new_ones((b, 1, height//4, width//4))
        return (boxes, prototypes), None


class MaskCourt(CourtPerception):
    def __init__(self):
        nn.Module.__init__(self)
        self.device_marker = nn.Parameter(torch.zeros(1))
        self.pose = nn.Module()
        self.pose.model = nn.ModuleList([nn.Identity()])
        self.action = nn.Identity()
        self.auxiliary = MaskPredictions()

    def pyramid(self, x):
        self.input_contiguous = x.is_contiguous()
        return x


class CourtPerceptionPreprocessingTest(unittest.TestCase):
    def test_linear_readout_restores_all_source_byte_levels_before_localization(self):
        head = SequenceHeatmaps().eval()
        head.preserve_source_pixels()
        head.readout = nn.Identity()
        values = torch.from_numpy(np.arange(256, dtype=np.float32)/255.0)
        gray = values.repeat(9*288*2).reshape(9,1,288,512)
        projected = torch.nn.functional.pixel_unshuffle(gray + .0003, 2)

        class Checked(Exception):
            pass

        def check_first_layer(module, args):
            self.assertTrue(torch.equal(args[0], gray.reshape(1,9,288,512)))
            raise Checked()

        hook = head.blocks[0].register_forward_pre_hook(check_first_layer)
        with self.assertRaises(Checked):
            head(projected)
        hook.remove()

    def test_native_input_layout_and_mask_survivors(self):
        model = MaskCourt().eval()
        frames = [np.zeros((80,120,3), dtype=np.uint8)]
        rows = model.detections(frames, roles=("auxiliary",))
        self.assertTrue(model.input_contiguous)
        self.assertEqual(len(rows), 1)
        self.assertEqual([item["class"] for item in rows[0]["auxiliary"]], ["ball"])
        self.assertAlmostEqual(rows[0]["auxiliary"][0]["confidence"], .9)

    def test_empty_batch_preserves_cardinality(self):
        self.assertEqual(MaskCourt().detections([], roles=("auxiliary",)), [])
