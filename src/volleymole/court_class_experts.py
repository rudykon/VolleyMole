"""Class-routed court perception with precision-preserving contact and ball experts."""
import torch
from torch import nn
from ultralytics.nn.tasks import DetectionModel

from .court_perception import ACTION_NAMES
from .court_perception_routed import FallbackExpert, RoutedCourtPerception


MODEL_ID = 'court-perception-yolo26x-class-experts'
CONTACT_CLASSES = ('ball', 'block', 'spike')


class ContactExpert(FallbackExpert):
    model_type = DetectionModel


class CourtActionExperts(nn.Module):
    def __init__(self, shared_head, contact_config):
        super().__init__()
        self.shared = shared_head
        self.contact = ContactExpert(contact_config)
        self.register_buffer('is_contact', torch.tensor([name in CONTACT_CLASSES for name in ACTION_NAMES]))

    def combine(self, maps, preserve_winner):
        parts = []
        for head, keep in ((self.shared, ~self.is_contact), (self.contact, self.is_contact)):
            raw, _ = head(maps)
            scores = raw[:, 4:]
            supported = keep[None, :, None]
            if preserve_winner:
                # The native deployed predictor first picks one winner per box, then
                # performs class-aware NMS. Don't relabel a discarded expert's box.
                supported = supported & keep[scores.argmax(1)][:, None, :]
            parts.append(torch.cat((raw[:, :4], scores.masked_fill(~supported, 0.)), dim=1))
        return torch.cat(parts, dim=2), None

    def forward(self, maps):
        # The official validation protocol uses multi-label NMS.
        return self.combine(maps, preserve_winner=False)

    def forward_inference(self, maps):
        return self.combine(maps, preserve_winner=True)


class ClassRoutedCourt(RoutedCourtPerception):
    def __init__(self, configs):
        super().__init__(configs)
        self.tracking.preserve_source_pixels()
        self.action = CourtActionExperts(self.action, configs['contact'])

    @classmethod
    def from_checkpoint(cls, path, device='cpu'):
        record = torch.load(path, map_location='cpu', weights_only=True)
        if record.get('architecture') != MODEL_ID:
            raise ValueError('Invalid class-routed court model')
        configs = record['configs']
        model = cls(configs)
        model.load_state_dict(record['state_dict'], strict=True)
        stem = model.pose.model[0].conv
        model.action.contact.fold(stem, configs['contact'])
        model.auxiliary.fold(stem, configs['ball'])
        return model.to(device).eval()
