"""Shared pose/action pyramid with a conditional small-ball expert on the common image stem."""
import torch
from torch import nn
from ultralytics.nn.tasks import SegmentationModel

from .court_perception import CourtPerception

MODEL_ID = "court-perception-yolo26x-routed"


class CourtPyramid(list):
    def __init__(self, features, stem, images):
        super().__init__(features)
        self.stem = stem
        self.images = images

    def subset(self, indices):
        return type(self)((x[indices] for x in self), self.stem[indices], self.images[indices])


class FallbackExpert(nn.Module):
    """Use a linear readout of the shared 96-channel patch features before the task-specific nonlinearities."""
    model_type = SegmentationModel

    def __init__(self, config):
        super().__init__()
        native = self.model_type(config, verbose=False)
        first, *rest = native.model
        self.projection = nn.Conv2d(96, first.conv.out_channels, 1, bias=False)
        self.normalize = first.bn
        self.activate = first.act
        self.tail = nn.ModuleList(rest)
        self.save = set(native.save)
        self.fused_first = None

    @torch.no_grad()
    def fold(self, shared_stem, config):
        """Compile the linear projection and BN exactly as the upstream FP16 checkpoint does.

        The projection and the shared patch filters are linear. Composing their kernels before
        the convolution avoids a second intermediate floating-point rounding. Every finite
        source filter was stored as FP16. The fused 3x3 readout is regenerated from the common
        stem when loading the artifact. Only routed frames execute this folded operator.
        """
        basis = shared_stem.weight.detach().cpu().double().flatten(1)
        projection = self.projection.weight.detach().cpu().double().flatten(1)
        kernel = (projection @ basis).reshape(-1, 3, 3, 3).half().float()
        native = self.model_type(config, verbose=False).eval()
        native.model[0].conv.weight.copy_(kernel)
        native.model[0].bn.load_state_dict(self.normalize.state_dict())
        for i, layer in enumerate(self.tail, start=1):
            native.model[i] = layer
        # Fusing with the pinned library also handles any future native head details.
        native.fuse(verbose=False)
        self.fused_first = native.model[0]

    def forward(self, features):
        if self.fused_first is None:
            x = self.activate(self.normalize(self.projection(features.stem)))
        else:
            x = self.fused_first(features.images.contiguous())
        outputs = [x if 0 in self.save else None]
        for layer in self.tail:
            if layer.f != -1:
                x = outputs[layer.f] if isinstance(layer.f, int) else [x if j == -1 else outputs[j] for j in layer.f]
            x = layer(x)
            outputs.append(x if layer.i in self.save else None)
        return x


class RoutedCourtPerception(CourtPerception):
    def __init__(self, configs):
        super().__init__(configs["pose"])
        self.auxiliary = FallbackExpert(configs["ball"])

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        state = torch.load(path, weights_only=True, map_location="cpu")
        if state.get("architecture") != MODEL_ID:
            raise ValueError("Unrecognized routed court perception checkpoint")
        model = cls(state["configs"])
        model.load_state_dict(state["state_dict"])
        model.action_ball_threshold = float(state.get("action_ball_threshold", .25))
        model.auxiliary.fold(model.pose.model[0].conv, state["configs"]["ball"])
        return model.to(device).eval()

    def pyramid(self, x):
        images = x
        layers = self.pose.model
        first = layers[0]
        stem = first.conv(x)
        x = first.act(first.bn(stem))
        outputs = [x if 0 in self.pose.save else None]
        for layer in layers[1:-1]:
            if layer.f != -1:
                x = outputs[layer.f] if isinstance(layer.f, int) else [x if j == -1 else outputs[j] for j in layer.f]
            x = layer(x)
            outputs.append(x if layer.i in self.pose.save else None)
        return CourtPyramid((outputs[j] for j in layers[-1].f), stem, images)
