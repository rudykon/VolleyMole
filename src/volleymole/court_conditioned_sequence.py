"""Use spatial and temporal evidence at their native clocks with two shared encoders."""
import numpy as np
import torch
from scipy.special import expit, logit
from torch import nn

from .action_spotting import CLASSES, TemporalHead, dense_probabilities, file_hash
from .rally_sequence import RallySequence, STATE_LABELS
from .sequence_calibration import SequenceCalibration


MODEL_ID = 'rally-sequence-videomae-court-bigru'


class MotionCalibration(nn.Module):
    def __init__(self):
        super().__init__()
        self.layers = nn.Sequential(nn.Linear(2*SequenceCalibration.input_dim, 64), nn.LayerNorm(64),
                                    nn.GELU(), nn.Linear(64, len(CLASSES)))

    def forward(self, x):
        return self.layers(x)

    def input_array(self, base, motion):
        return np.concatenate((SequenceCalibration.inputs(base), SequenceCalibration.inputs(motion)), 1)


class CourtConditionedSequence(RallySequence):
    def __init__(self, record):
        super().__init__(record['visual_config'],record['processor'],record['inference'],record['calibration'])
        self.motion = TemporalHead(input_dim=2832)
        self.motion_calibration = MotionCalibration()
        self.routing = record['routing']

    @classmethod
    def from_checkpoint(cls,path,device='cpu'):
        record=torch.load(path,weights_only=True,map_location='cpu')
        if (record.get('model_id')!=MODEL_ID or record['action_labels']!=list(CLASSES)
                or record['state_labels']!=list(STATE_LABELS)):
            raise ValueError('Unexpected court-conditioned model')
        model=cls(record)
        model.load_state_dict(record['state_dict'],strict=True)
        model.model_id=MODEL_ID
        model.sha256=file_hash(path)
        if torch.device(device).type=='cuda':
            model.visual.half()
        return model.to(device).eval()

    @torch.inference_mode()
    def fusion_probabilities(self, base, motion_logits):
        x = self.motion_calibration.input_array(base,motion_logits)
        device=next(self.motion_calibration.parameters()).device
        expert=np.concatenate([self.motion_calibration(torch.as_tensor(part,device=device)).cpu().numpy()
                               for part in np.array_split(x,max(1,(len(x)+4095)//4096))])
        conf=self.routing
        return expit(base*np.asarray(conf['base_weight']) + expert*np.asarray(conf['expert_weight'])
                     + motion_logits*np.asarray(conf['motion_weight']) - logit(np.asarray(conf['thresholds'])))

    def action_probabilities(self, features):
        video, court=features
        base=logit(np.clip(super().action_probabilities(video),1e-5,1-1e-5))
        motion=logit(np.clip(dense_probabilities(self.motion,court),1e-5,1-1e-5))
        return self.fusion_probabilities(base,motion)

    def spot_context(self, video, court, times):
        # The inherited clock validator expects one row per source frame.
        class Streams(tuple):
            def __len__(self):
                return len(self[0])
        if len(video)!=len(court):
            raise ValueError('Spatial and temporal input clocks disagree')
        return super().spot_dense_features(Streams((video,court)),times)
