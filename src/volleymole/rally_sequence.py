"""Multitask VideoMAE encoder for rally states and dense action proposals."""
from __future__ import annotations

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F

from .action_spotting import CLASSES, TemporalHead, dense_probabilities, file_hash, proposals
from .state_model import StateEvidence, uniform_indices
from .sequence_calibration import NetContactHead, SequenceCalibration, preceding_spike_support, supported_block_logits


STATE_LABELS = ('no-play', 'play', 'service')
MODEL_ID = 'rally-sequence-videomae-base-bigru-multitask'


class RallySequence(nn.Module):
    def __init__(self, config, processor, inference, calibration=None, net_expert=None, block_support=None):
        super().__init__()
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEImageProcessor
        self.visual = VideoMAEForVideoClassification(VideoMAEConfig.from_dict(config))
        self.processor = VideoMAEImageProcessor.from_dict(processor)
        self.spotter = TemporalHead(input_dim=7 * self.visual.config.hidden_size)
        self.inference = inference
        self.block_support = block_support
        self.net_config = net_expert
        if net_expert is not None:
            self.net_expert = NetContactHead()
        self.calibration_config = calibration
        if calibration is not None:
            self.calibration = SequenceCalibration()

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        record = torch.load(path, weights_only=True, map_location='cpu')
        if (record['model_id'] != MODEL_ID or record['action_labels'] != list(CLASSES)
                or record['state_labels'] != list(STATE_LABELS)):
            raise ValueError('Unsupported rally sequence model or ontology')
        model = cls(record['visual_config'], record['processor'], record['inference'],
                    record.get('calibration'), record.get('net_expert'), record.get('block_support'))
        model.load_state_dict(record['state_dict'], strict=True)
        model.sha256 = file_hash(path)
        model.model_id = MODEL_ID
        if torch.device(device).type == 'cuda':
            model.visual.half()
        return model.to(device).eval()

    @staticmethod
    def encode(frames_bgr):
        """Prepare shared RGB input, preserving each head's original temporal sampling."""
        if not len(frames_bgr):
            raise ValueError('At least one source frame is required')
        images = []
        for frame in frames_bgr:
            if frame.ndim != 3 or frame.shape[-1] != 3 or frame.dtype != np.uint8:
                raise ValueError('Expected 8-bit BGR frames')
            images.append(cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), (224, 224)))
        return np.stack(images)

    def _pixels(self, clips):
        weight = next(self.visual.parameters())
        pixels = torch.as_tensor(clips, device=weight.device).permute(0, 1, 4, 2, 3).float()
        mean = pixels.new_tensor(self.processor.image_mean)[None, None, :, None, None]
        std = pixels.new_tensor(self.processor.image_std)[None, None, :, None, None]
        return ((pixels / 255 - mean) / std).to(weight.dtype)

    @torch.inference_mode()
    def classify_features(self, images):
        indices = uniform_indices(len(images))
        pixels = self._pixels(np.asarray(images)[indices][None]).contiguous()
        logits = self.visual(pixels).logits
        probabilities = logits[0].softmax(-1).float().cpu().tolist()
        best = int(np.argmax(probabilities))
        return StateEvidence(STATE_LABELS[best], probabilities[best], dict(zip(STATE_LABELS, probabilities)), indices)

    def classify(self, frames_bgr):
        return self.classify_features(self.encode(frames_bgr))

    @torch.inference_mode()
    def dense_features(self, images, *, include_net=None):
        """Pool per-tubelet activations for the recurrent action head at the input clock."""
        result = []
        if include_net is None:
            include_net = self.net_config is not None
        for start in range(0, len(images), 64):
            frames = images[start:start+64]
            if len(frames) % 16:
                frames = np.concatenate((frames, np.repeat(frames[-1:], (-len(frames)) % 16, axis=0)))
            clips = frames.reshape(-1, 16, 224, 224, 3)
            outputs = self.visual.videomae(self._pixels(clips), output_hidden_states=include_net)
            tokens = outputs.last_hidden_state.reshape(-1, 14, 14, 768)
            activation = self.visual.fc_norm(tokens).float().permute(0, 3, 1, 2)
            grid = torch.cat((F.adaptive_avg_pool2d(activation, 1).flatten(1),
                              F.adaptive_avg_pool2d(activation, (2, 3)).flatten(1)), dim=1)
            if include_net:
                middle = outputs.hidden_states[6].reshape(-1, 14, 14, 768)
                middle = F.layer_norm(middle.float(), (768,)).permute(0, 3, 1, 2)
                early_net = F.adaptive_avg_pool2d(middle[:, :, 3:12, 4:10], (2, 2)).flatten(1)
                late_net = F.adaptive_avg_pool2d(activation[:, :, 3:12, 4:10], (2, 2)).flatten(1)
                grid = torch.cat((grid, early_net, late_net), dim=1)
            result.append(grid.half().cpu().numpy())
        if not result:
            raise ValueError('At least one source frame is required')
        return np.repeat(np.concatenate(result), 2, axis=0)[:len(images)].astype(np.float32)

    @torch.inference_mode()
    def action_probabilities(self, features):
        scores = dense_probabilities(self.spotter, features[:, :7*768], self.inference['window'], self.inference['stride'])
        if self.calibration_config is None:
            return scores
        from scipy.special import expit, logit
        config = self.calibration_config
        # The first checkpoint already includes its original operating points in the learned biases.
        raw = logit(np.clip(scores, 1e-6, 1-1e-6)) + logit(np.asarray(config['raw_thresholds'], dtype=np.float32))
        inputs = self.calibration.inputs(raw)
        device = next(self.calibration.parameters()).device
        batches = (inputs[i:i+4096] for i in range(0, len(inputs), 4096))
        calibrated = np.concatenate([self.calibration(torch.as_tensor(batch, device=device)).cpu().numpy()
                                     for batch in batches])
        mixing = config['mixing']
        adjusted = calibrated * (1-mixing) + raw * mixing - logit(np.asarray(config['thresholds'], dtype=np.float32))
        if self.net_config is not None:
            prior = logit(np.clip(expit(adjusted), 1e-6, 1-1e-6))
            local = self.net_expert.logits(features[:, 7*768:], prior)
            blend = np.asarray(self.net_config['blend'], dtype=np.float32)
            bias = np.asarray(self.net_config['bias'], dtype=np.float32)
            adjusted = (1-blend)*prior + blend*local - bias
        if self.block_support is not None:
            config = self.block_support
            support = preceding_spike_support(adjusted[:, 3], config['past'], config['future'])
            adjusted[:, 4] = supported_block_logits(adjusted[:, 4], support, config['mode'], config['weight']) - config['bias']
        return expit(adjusted)

    def spot_features(self, images, source_times):
        return self.spot_dense_features(self.dense_features(images), source_times)

    def spot_dense_features(self, features, source_times):
        times = np.asarray(source_times, dtype=float)
        if times.shape != (len(features),) or not len(times):
            raise ValueError('Every action frame needs one source timestamp')
        period = 1 / self.inference['fps']
        if not np.isfinite(times).all() or times[0] < 0 or np.any(np.abs(np.diff(times)-period) > .26*period):
            raise ValueError('Action frames must use the trained dense sampling rate')
        scores = self.action_probabilities(features)
        rows = proposals(scores, times, self.inference['threshold'], self.inference['nms_sec'])
        return [dict(row, source_time_sec=row['time_sec'], model_id=self.model_id, model_sha256=self.sha256,
                     evidence_kind='local_action_model', observation_status='candidate',
                     uncertainty='Visual candidate; verify the source before describing a contact or outcome.') for row in rows]

    def predict_frames(self, frames_bgr, source_times):
        return self.spot_features(self.encode(frames_bgr), source_times)
