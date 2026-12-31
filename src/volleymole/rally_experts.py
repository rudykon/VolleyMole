"""Task-routed rally states and actions with a jointly factorized 4x4 RGB patch bank."""
from __future__ import annotations

import hashlib
import math
from pathlib import Path
import zlib

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import resnet18

from .action_spotting import CLASSES, FrozenRGB, TemporalHead, dense_probabilities, file_hash, proposals
from .state_model import StateEvidence, uniform_indices

MODEL_ID = 'rally-state-action-videomae-resnet18-bigru-shared-patch-experts'
STATE_LABELS = ('no-play', 'play', 'service')
STATE_STEM = 'videomae.embeddings.patch_embeddings.projection.weight'
EVENT_STEM = 'body.0.weight'


def tensor_hash(tensor):
    return hashlib.sha256(tensor.detach().cpu().contiguous().numpy().tobytes()).hexdigest()


def pack_weights(weights):
    """Losslessly compress each tensor after bringing matching byte positions together."""
    packed = {}
    for name, tensor in weights.items():
        array = tensor.detach().cpu().contiguous().numpy()
        if array.nbytes < 256:
            packed[name] = tensor.cpu()
            continue
        lanes = array.reshape(-1).view(np.uint8).reshape(-1, array.dtype.itemsize).T.copy()
        data = zlib.compress(lanes.tobytes(), level=3)
        if len(data) >= array.nbytes:
            packed[name] = tensor.cpu()
            continue
        packed[name] = torch.from_numpy(np.frombuffer(data, dtype=np.uint8).copy())
    return packed


def unpack_weights(packed, template):
    if set(packed) != set(template):
        raise ValueError('Invalid expert tensor inventory')
    result = {}
    for name, source in packed.items():
        expected = template[name]
        if source.shape == expected.shape and source.dtype == expected.dtype:
            result[name] = source
            continue
        if source.ndim != 1 or source.dtype != torch.uint8:
            raise ValueError(f'Invalid compressed expert tensor {name}')
        size = expected.numel() * expected.element_size()
        reader = zlib.decompressobj()
        data = reader.decompress(source.numpy().tobytes(), size+1)
        if len(data) != size or not reader.eof or reader.unused_data or reader.unconsumed_tail:
            raise ValueError(f'Incorrect decompressed length for {name}')
        lanes = np.frombuffer(data, dtype=np.uint8).reshape(expected.element_size(), expected.numel())
        array = lanes.T.copy().reshape(-1).view(expected.numpy().dtype).reshape(expected.shape)
        result[name] = torch.from_numpy(array)
    return result


class SharedPatchBasis(nn.Module):
    """Complete, learned 4x4 RGB basis, with a distinct projection for each receptive field."""

    def __init__(self, basis, state_coefficients, event_coefficients):
        super().__init__()
        if (basis.dtype != torch.float64 or basis.shape != (48, 48)
                or state_coefficients.shape != (768*2*4*4, 48) or event_coefficients.shape != (64*2*2, 48)):
            raise ValueError('Invalid shared patch factor dimensions')
        self.register_buffer('basis', basis)
        self.register_buffer('state_coefficients', state_coefficients)
        self.register_buffer('event_coefficients', event_coefficients)

    @classmethod
    def factor(cls, state, event):
        if state.shape != (768, 3, 2, 16, 16) or event.shape != (64, 3, 7, 7):
            raise ValueError('Unexpected pretrained input convolution dimensions')
        state_tiles = state.double().reshape(768,3,2,4,4,4,4).permute(0,2,3,5,1,4,6).reshape(-1,48)
        # The ResNet 7x7 support occupies the lower-right 7x7 of the four 4x4 tiles.
        padded = F.pad(event.double(), (1,0,1,0))
        event_tiles = padded.reshape(64,3,2,4,2,4).permute(0,2,4,1,3,5).reshape(-1,48)
        state_cov = state_tiles.T @ state_tiles
        event_cov = event_tiles.T @ event_tiles
        covariance = state_cov / state_cov.trace() + event_cov / event_cov.trace()
        _, vectors = torch.linalg.eigh(covariance)
        basis = vectors.flip(1).T.contiguous()
        signs = basis.gather(1, basis.abs().argmax(1, keepdim=True)).sign()
        basis *= signs
        return cls(basis, state_tiles @ basis.T, event_tiles @ basis.T)

    def native_kernel(self, task):
        if task == 'state':
            tiles = self.state_coefficients @ self.basis
            return tiles.reshape(768,2,4,4,3,4,4).permute(0,4,1,2,5,3,6).reshape(768,3,2,16,16).float()
        if task == 'event':
            tiles = self.event_coefficients @ self.basis
            return tiles.reshape(64,2,2,3,4,4).permute(0,3,1,4,2,5).reshape(64,3,8,8)[:, :, 1:, 1:].contiguous().float()
        raise ValueError('Unknown patch expert')

    def explicit_state(self, x, bias=None):
        """Evaluate shared filters and the state projection without fusion, in float64."""
        batch, _, frames, height, width = x.shape
        x = x.transpose(1,2).reshape(batch*frames,3,height,width).double()
        patch = F.conv2d(x, self.basis.reshape(48,3,4,4), stride=4)
        patch = patch.reshape(batch, frames, 48, patch.shape[-2], patch.shape[-1]).transpose(1,2)
        weights = self.state_coefficients.reshape(768,2,4,4,48).permute(0,4,1,2,3)
        return F.conv3d(patch, weights, None if bias is None else bias.double(), stride=(2,4,4))

    def explicit_event(self, x):
        """Evaluate the ResNet projection at the original 2-pixel stride."""
        patch = F.conv2d(F.pad(x.double(), (4,3,4,3)), self.basis.reshape(48,3,4,4), stride=2)
        weights = self.event_coefficients.reshape(64,2,2,48).permute(0,3,1,2)
        return F.conv2d(patch, weights, dilation=2)


class EventEncoder(FrozenRGB):
    """Native FrozenRGB forward/preprocessing with checkpoint-supplied weights."""

    def __init__(self):
        nn.Module.__init__(self)
        self.body = nn.Sequential(*list(resnet18(weights=None).children())[:-2])
        self.register_buffer('mean', torch.tensor([.485,.456,.406])[None,:,None,None])
        self.register_buffer('std', torch.tensor([.229,.224,.225])[None,:,None,None])


class RallyExperts(nn.Module):
    def __init__(self, visual_config, processor_config, inference):
        super().__init__()
        from transformers import VideoMAEConfig, VideoMAEForVideoClassification, VideoMAEImageProcessor
        self.state_expert = VideoMAEForVideoClassification(VideoMAEConfig.from_dict(visual_config))
        self.processor = VideoMAEImageProcessor.from_dict(processor_config)
        self.event_encoder = EventEncoder()
        self.event_head = TemporalHead()
        self.inference = inference

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        record = torch.load(path, weights_only=True, map_location='cpu')
        if (record['model_id'] != MODEL_ID or record['state_labels'] != list(STATE_LABELS)
                or record['event_labels'] != list(CLASSES) or record['format_version'] != 1):
            raise ValueError('Unsupported task-routed expert checkpoint')
        model = cls(record['visual_config'], record['processor'], record['inference'])
        basis = SharedPatchBasis(**record['shared_patch'])
        for task, module, name in [('state', model.state_expert, STATE_STEM), ('event', model.event_encoder, EVENT_STEM)]:
            template = dict(module.state_dict())
            del template[name]
            weights = unpack_weights(record['tails'][task], template)
            stem = basis.native_kernel(task)
            correction = record['corrections'][task]
            stem.view(-1)[correction['indices']] = correction['values']
            if tensor_hash(stem) != record['stem_sha256'][task]:
                raise ValueError(f'The shared basis did not reconstruct the pinned {task} stem')
            weights[name] = stem
            module.load_state_dict(weights, strict=True)
        model.event_head.load_state_dict(unpack_weights(record['tails']['head'], model.event_head.state_dict()))
        model.model_id = MODEL_ID
        model.sha256 = file_hash(Path(path))
        model.event_encoder.sha256 = record['source_sha256']['event_encoder']
        if torch.device(device).type == 'cuda':
            model.state_expert.half()
        return model.to(device).eval()

    @staticmethod
    def encode(frames_bgr):
        if not len(frames_bgr):
            raise ValueError('State inference needs at least one frame')
        return np.stack([cv2.resize(cv2.cvtColor(f, cv2.COLOR_BGR2RGB), (224,224)) for f in frames_bgr])

    @torch.inference_mode()
    def classify_features(self, images):
        indices = uniform_indices(len(images))
        pixels = self.processor([images[i] for i in indices], return_tensors='pt')['pixel_values']
        weight = next(self.state_expert.parameters())
        logits = self.state_expert(pixel_values=pixels.to(weight.device, dtype=weight.dtype)).logits
        probs = logits.softmax(-1)[0].float().cpu().numpy()
        if not np.isfinite(probs).all():
            raise RuntimeError('Nonfinite rally state expert output')
        best = int(probs.argmax())
        return StateEvidence(STATE_LABELS[best], float(probs[best]), dict(zip(STATE_LABELS,map(float,probs))), indices)

    def classify(self, frames_bgr):
        return self.classify_features(self.encode(frames_bgr))

    def encode_event_frames(self, frames_bgr, batch_size=64):
        return self.event_encoder.encode(frames_bgr, batch_size=batch_size)

    def action_probabilities(self, features):
        return dense_probabilities(self.event_head, features, self.inference['window'], self.inference['stride'])

    def spot_dense_features(self, features, source_times):
        times = np.asarray(source_times, dtype=float)
        if times.shape != (len(features),) or not len(times) or not np.isfinite(times).all() or times[0]<0:
            raise ValueError('Each event frame needs a finite source timestamp')
        step = 1/self.inference['fps']
        if np.any(np.abs(np.diff(times)-step) > .26*step):
            raise ValueError('Action frames must use the trained dense sampling rate')
        scores = self.action_probabilities(features)
        events = proposals(scores,times,self.inference['threshold'],self.inference['nms_sec'])
        return [dict(row, source_time_sec=row['time_sec'], model_id=self.model_id, model_sha256=self.sha256,
                     feature_compute_policy=self.event_encoder.compute_policy, evidence_kind='local_action_model',
                     observation_status='candidate',
                     uncertainty='Uncalibrated visual proposal; contact, success and score require contextual verification.') for row in events]

    def predict_frames(self, frames_bgr, source_times):
        return self.spot_dense_features(self.encode_event_frames(frames_bgr),source_times)
