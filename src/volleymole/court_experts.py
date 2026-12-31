"""Conditional detector experts branching from shared nonlinear YOLO26x features."""
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.nn.tasks import DetectionModel, SegmentationModel

from .court_perception import CourtPerception


MODEL_ID = 'court-perception-yolo26x-p2-experts'


class Pyramid(list):
    """Pose prediction uses the standard three maps, specialists also read P2."""

    def subset(self, indices):
        maps = type(self)(x[indices] for x in self)
        maps.p2 = self.p2[indices]
        return maps


class BoxExpert(nn.Module):
    def __init__(self, yaml, segmentation):
        super().__init__()
        # Start after stride-four C2f. Neither expert contains an independent image encoder.
        model_type = SegmentationModel if segmentation else DetectionModel
        model = model_type(yaml, verbose=False)
        self.tail = nn.ModuleList(list(model.model)[3:])
        self.bridge = nn.Sequential(nn.Conv2d(384, 96, 1), nn.SiLU(),
                                    nn.Conv2d(96, 96, 3, padding=1, groups=96), nn.SiLU(),
                                    nn.Conv2d(96, 32, 1))
        self.direct = nn.Conv2d(384, 32, 1)
        self.context = nn.Conv2d(384, 32, 1)
        nn.init.zeros_(self.context.weight)
        nn.init.zeros_(self.context.bias)

    def boundary(self, p2, p3):
        return self.direct(p2) + self.bridge(p2) + F.interpolate(
            self.context(p3), size=p2.shape[-2:], mode='nearest')

    def suffix(self, x):
        saved = [None, None, x]
        for layer in self.tail:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [
                    x if i == -1 else saved[i] for i in layer.f]
            x = layer(x)
            saved.append(x)
        return x

    def forward(self, maps):
        return self.suffix(self.boundary(maps.p2, maps[0]))


class CourtExperts(CourtPerception):
    def __init__(self, configs):
        super().__init__(configs['pose'])
        self.action = BoxExpert(configs['action'], False)
        self.auxiliary = BoxExpert(configs['ball'], True)

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        record = torch.load(path, map_location='cpu', weights_only=True)
        if record['architecture'] != MODEL_ID:
            raise ValueError('Invalid expert checkpoint')
        model = cls(record['configs'])
        model.load_state_dict(record['state_dict'], strict=True)
        return model.to(device).eval()

    def pyramid(self, x):
        saved = []
        for layer in self.pose.model[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [
                    x if i == -1 else saved[i] for i in layer.f]
            x = layer(x)
            saved.append(x if layer.i in self.pose.save or layer.i == 2 else None)
        result = Pyramid(saved[i] for i in self.pose.model[-1].f)
        result.p2 = saved[2]
        return result
