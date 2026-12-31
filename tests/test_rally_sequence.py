import unittest
from unittest.mock import patch

import numpy as np
import torch

from volleymole.rally_sequence import RallySequence
from volleymole.sequence_calibration import NetContactHead, SequenceCalibration, preceding_spike_support, supported_block_logits


class RallySequenceTests(unittest.TestCase):
    def test_encode_preserves_rgb_order_and_sampling(self):
        frame = np.tile(np.uint8([23, 35, 71]), (120, 190, 1))
        encoded = RallySequence.encode([frame]*9)
        self.assertEqual(encoded.shape, (9, 224, 224, 3))
        self.assertEqual(encoded.dtype, np.uint8)
        np.testing.assert_equal(encoded[3, 90, 50], [71, 35, 23])

    def test_single_frame_temporal_context(self):
        features = SequenceCalibration.inputs(np.asarray([[1, 2, 3, 4, 5, 6]], dtype=np.float32))
        self.assertEqual(features.shape, (1, SequenceCalibration.input_dim))
        self.assertTrue(np.isfinite(features).all())
        x = np.random.default_rng(2).normal(size=(201, 6)).astype(np.float32)
        self.assertEqual(SequenceCalibration.inputs(x).shape, (201, SequenceCalibration.input_dim))

    def test_spike_support_window_respects_time_direction(self):
        values = np.array([-3,-3,4,-3,-3,-3,-3],dtype=np.float32)
        support = preceding_spike_support(values,2,0)
        np.testing.assert_array_equal(support,[-3,-3,4,4,4,-3,-3])
        adjusted = supported_block_logits(np.zeros(7),support,'veto',2.)
        np.testing.assert_array_equal(adjusted,[-6,-6,0,0,0,-6,-6])

    def test_rejects_irregular_action_clock_before_inference(self):
        sequence = RallySequence.__new__(RallySequence)
        torch.nn.Module.__init__(sequence)
        sequence.inference = {'fps':25.}
        with patch.object(sequence, 'action_probabilities', side_effect=AssertionError('Inference reached')):
            with self.assertRaises(ValueError):
                sequence.spot_dense_features(np.zeros((3, 7*768)), [0., .05, .40])

    def test_net_head_overlaps_match_single_short_forward(self):
        head = NetContactHead().eval()
        features = np.zeros((4, head.input_dim), dtype=np.float16)
        prior = np.zeros((4, 6), dtype=np.float32)
        with torch.inference_mode():
            expected = head(torch.as_tensor(features).float()[None], torch.as_tensor(prior)[None])[0]
            actual = head.logits(features, prior)
        np.testing.assert_allclose(actual, expected.numpy())


if __name__ == '__main__':
    unittest.main()
