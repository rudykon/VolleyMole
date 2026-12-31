import unittest

import torch
from torch.nn import functional as F

from volleymole.rally_experts import SharedPatchBasis, pack_weights, unpack_weights


class RallyExpertTests(unittest.TestCase):
    def test_lossless_codec_preserves_signed_zero_nan_and_integer_bits(self):
        data = {
            'float': torch.tensor([-0.0, 0.0, float('nan'), 5.0]).repeat(1000),
            'integer': torch.arange(200, dtype=torch.int64),
            'scalar': torch.tensor(2.5),
        }
        packed = pack_weights(data)
        self.assertLess(packed['float'].nbytes, data['float'].nbytes)
        restored = unpack_weights(packed, data)
        for key in data:
            self.assertEqual(data[key].numpy().tobytes(), restored[key].numpy().tobytes())
        with self.assertRaisesRegex(ValueError, 'decompressed length'):
            unpack_weights({**packed, 'float': packed['float'][:-1]}, data)

    def test_shared_projection_is_exact_for_both_native_receptive_fields(self):
        rng = torch.Generator().manual_seed(215)
        state = torch.randn(768, 3, 2, 16, 16, generator=rng)
        event = torch.randn(64, 3, 7, 7, generator=rng)
        basis = SharedPatchBasis.factor(state, event)
        self.assertTrue(torch.equal(basis.native_kernel('state'), state))
        self.assertTrue(torch.equal(basis.native_kernel('event'), event))
        state_clip = torch.randn(1, 3, 2, 17, 32, dtype=torch.float64, generator=rng)
        event_frame = torch.randn(1, 3, 17, 32, dtype=torch.float64, generator=rng)
        self.assertTrue(torch.allclose(basis.explicit_state(state_clip),
                                       F.conv3d(state_clip, state.double(), stride=(2, 16, 16)), atol=1e-10, rtol=0.))
        self.assertTrue(torch.allclose(basis.explicit_event(event_frame),
                                       F.conv2d(event_frame, event.double(), stride=2, padding=3), atol=1e-10, rtol=0.))


if __name__ == '__main__':
    unittest.main()
