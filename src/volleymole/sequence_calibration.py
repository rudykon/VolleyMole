"""Calibrate action evidence against the surrounding rally's score distribution."""
import numpy as np
from scipy.ndimage import maximum_filter1d, uniform_filter1d
import torch
from torch import nn


class SequenceCalibration(nn.Module):
    input_dim = 6 * 15

    def __init__(self):
        super().__init__()
        self.network = nn.Sequential(nn.Linear(self.input_dim, 48), nn.LayerNorm(48), nn.GELU(), nn.Linear(48, 6))

    def forward(self, x):
        return self.network(x)

    @staticmethod
    def inputs(logits):
        x = np.asarray(logits, dtype=np.float32)
        if x.ndim != 2 or x.shape[1] != 6 or not len(x):
            raise ValueError('Expected six aligned action score streams')
        features = [x]
        for length in (51, 151):
            mean = uniform_filter1d(x, length, axis=0, mode='reflect')
            std = np.sqrt(np.maximum(uniform_filter1d(x*x, length, axis=0, mode='reflect') - mean*mean, .12))
            peaks = maximum_filter1d(x, length, axis=0, mode='reflect')
            features.extend(((x-mean)/std, x-peaks, mean, std))
        for offset in (6, 15, 32):
            peak = maximum_filter1d(x, max(3, offset), axis=0, mode='nearest')
            indices = np.arange(len(peak))
            features.extend((peak[np.maximum(indices-offset, 0)], peak[np.minimum(indices+offset, len(peak)-1)]))
        return np.concatenate(features, axis=1)


class NetContactHead(nn.Module):
    """Refine action scores using center-court patches from VideoMAE layers 6 and 12."""

    input_dim = 2 * 4 * 768

    def __init__(self):
        super().__init__()
        self.register_buffer('mean', torch.zeros(self.input_dim))
        self.register_buffer('scale', torch.ones(self.input_dim))
        self.project = nn.Sequential(nn.Linear(self.input_dim, 96), nn.LayerNorm(96), nn.GELU(), nn.Dropout(.22))
        self.gru = nn.GRU(96*2+6, 64, batch_first=True, bidirectional=True)
        self.classifier = nn.Linear(128, 6)

    def forward(self, value, prior):
        x = self.project((value-self.mean)/self.scale)
        motion = x - torch.cat((x[:, :1], x[:, :-1]), dim=1)
        output, _ = self.gru(torch.cat((x, motion, prior), dim=-1))
        return self.classifier(output)

    @torch.inference_mode()
    def logits(self, features, prior):
        device = next(self.parameters()).device
        values = np.zeros((len(features), 6), dtype=np.float64)
        counts = np.zeros(len(features), dtype=np.int32)
        for start in range(0, len(features), 96):
            end = min(len(features), start+192)
            x = torch.as_tensor(features[start:end], device=device).float().unsqueeze(0)
            p = torch.as_tensor(prior[start:end], device=device).float().unsqueeze(0)
            values[start:end] += self(x, p)[0].cpu().numpy()
            counts[start:end] += 1
            if end == len(features):
                break
        return (values / counts[:, None]).astype(np.float32)


def preceding_spike_support(spike_logits, past, future):
    """Measure the strongest nearby spike, allowing small localization error around contact."""
    if past < 0 or future < 0 or not len(spike_logits):
        raise ValueError('Invalid spike support window')
    padded = np.pad(np.asarray(spike_logits, dtype=np.float32), (past, future), mode='edge')
    return np.lib.stride_tricks.sliding_window_view(padded, past+future+1).max(axis=1)


def supported_block_logits(block_logits, spike_support, mode, weight):
    if mode == 'veto':
        return block_logits + weight*np.minimum(0, spike_support)
    if mode == 'blend':
        return (1-weight)*block_logits + weight*np.clip(spike_support, -8, 8)
    raise ValueError('Unknown block support mode')
