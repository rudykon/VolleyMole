"""Shared YOLO26x court perception, with dense and sequence outputs in source pixels."""
from collections import deque

import cv2
import numpy as np
import torch
from torch import nn
from torch.nn import functional as F
from ultralytics.data.augment import LetterBox
from ultralytics.nn.modules.head import Detect, Segment
from ultralytics.nn.tasks import PoseModel
from ultralytics.utils.nms import non_max_suppression
from ultralytics.utils.ops import process_mask, scale_boxes, scale_coords

from .vball_primitives import estimate_ball_radius, postprocess_heatmap_output, preprocess_frames

MODEL_ID = "court-perception-yolo26x-multitask"
ACTION_NAMES = ("ball", "block", "receive", "set", "spike", "serve")


class ActionHead(Detect):
    legacy = True


class BallHead(Segment):
    legacy = True


class FeatureAdapter(nn.Module):
    def __init__(self, source_channels, target_channels):
        super().__init__()
        self.projection = nn.Conv2d(source_channels, target_channels, 1)
        self.context = nn.Sequential(
            nn.Conv2d(target_channels, target_channels, 3, padding=1, groups=target_channels),
            nn.SiLU(),
            nn.Conv2d(target_channels, target_channels, 1),
        )

    def forward(self, x):
        y = self.projection(x)
        return y + self.context(y)


class CourtBoxes(nn.Module):
    def __init__(self, kind):
        super().__init__()
        dims = (64, 128, 256)
        self.adapters = nn.ModuleList(FeatureAdapter(c, d) for c, d in zip((384, 768, 768), dims))
        if kind == "action":
            self.head = ActionHead(nc=6, ch=dims)
        else:
            self.head = BallHead(nc=1, nm=32, npr=64, ch=dims)
        self.head.stride = torch.tensor([8., 16., 32.])

    def features(self, maps):
        return [layer(x) for layer, x in zip(self.adapters, maps)]

    def forward(self, maps):
        return self.head(self.features(maps))


class HeatmapBlock(nn.Module):
    def __init__(self, input_channels, output_channels, width):
        super().__init__()
        self.depthwise = nn.Conv2d(input_channels, input_channels, 3, padding=1, groups=input_channels, bias=False)
        self.pointwise = nn.Conv2d(input_channels, output_channels, 1)
        self.scale = nn.Parameter(torch.ones(width))
        self.offset = nn.Parameter(torch.zeros(width))

    def forward(self, x):
        return self.pointwise(self.depthwise(x)).relu() * self.scale + self.offset


class SequenceHeatmaps(nn.Module):
    """Decode stride-two stem patches and nine-frame motion into full-resolution heatmaps."""
    def __init__(self):
        super().__init__()
        self.readout = nn.Conv2d(96, 4, 1, bias=False)
        self.blocks = nn.ModuleList(HeatmapBlock(a, b, w) for a, b, w in (
            (9, 32, 512), (32, 32, 512), (32, 64, 256), (64, 128, 128),
            (192, 64, 256), (96, 32, 512)))
        self.logits = nn.Conv2d(32, 9, 1)
        self.register_buffer("calibration", torch.zeros(5))
        self.register_buffer("pixel_levels", None, persistent=False)

    def preserve_source_pixels(self):
        # The production decoder divides uint8 grayscale pixels by 255 in NumPy FP32.
        self.pixel_levels = torch.from_numpy(np.arange(256, dtype=np.float32) / 255.0)

    def forward(self, stem):
        gray = F.pixel_shuffle(self.readout(stem), 2).reshape(-1, 9, 288, 512)
        if self.pixel_levels is not None and not self.training:
            gray = self.pixel_levels[(gray * 255).round().long().clamp_(0, 255)]
        a, b, c, d, e, f = self.blocks
        high = b(a(gray))
        middle = c(F.max_pool2d(high, 2))
        small = d(F.max_pool2d(middle, 2))
        middle_out = e(torch.cat((F.interpolate(small, scale_factor=2), middle), dim=1))
        full = f(torch.cat((F.interpolate(middle_out, scale_factor=2), high), dim=1))
        adjacent = gray * .225 + .45
        change = torch.cat((adjacent[:, 1:2] - adjacent[:, :1],
                            (adjacent[:, 2:] - adjacent[:, :-2]) * .5,
                            adjacent[:, -1:] - adjacent[:, -2:-1]), dim=1)
        slope, bias, mix, base, shift = self.calibration
        motion = torch.sigmoid(slope * (change.abs() - bias))
        heat = torch.sigmoid(self.logits(full) * motion)
        pool = F.max_pool2d(heat, (1,23), stride=1, padding=(0,11))
        pool = F.max_pool2d(pool, (23,1), stride=1, padding=(11,0))
        support = torch.maximum(pool[:, [1,0,1,2,3,4,5,6,7]], pool[:, [1,2,3,4,5,6,7,8,7]])
        return (heat * (base + mix * support) + shift).clamp(0, 1)


class CourtPerception(nn.Module):
    def __init__(self, pose_config):
        super().__init__()
        self.pose = PoseModel(pose_config, verbose=False)
        self.pose.end2end = False
        self.action = CourtBoxes("action")
        self.auxiliary = CourtBoxes("ball")
        self.tracking = SequenceHeatmaps()
        self.action_ball_threshold = .25
        self.reset()

    def reset(self):
        self.last_grays = []
        self.previous_gray = None
        self.radius_state = {"raw_history": deque(maxlen=5), "filtered_history": deque(maxlen=12),
                             "smoothed_radius": 0.}

    @classmethod
    def from_checkpoint(cls, path, device="cpu"):
        checkpoint = torch.load(path, map_location="cpu", weights_only=True)
        if checkpoint.get("architecture") != MODEL_ID:
            raise ValueError("Unrecognized court perception architecture")
        network = cls(checkpoint["pose_config"])
        network.load_state_dict(checkpoint["state_dict"])
        return network.to(device).eval()

    def pyramid(self, x):
        saved = []
        modules = self.pose.model
        for layer in modules[:-1]:
            if layer.f != -1:
                x = saved[layer.f] if isinstance(layer.f, int) else [x if j == -1 else saved[j] for j in layer.f]
            x = layer(x)
            saved.append(x if layer.i in self.pose.save else None)
        return [saved[i] for i in modules[-1].f]

    def place_tracking(self, device):
        # Replicate only the shared 3x3 basis (2,592 coefficients). The complete
        # image pyramid and the tracking parameters have one owner each.
        self.tracking.to(device)
        self.register_buffer("_tracking_stem", self.pose.model[0].conv.weight.detach().to(device), persistent=False)

    def heatmaps(self, gray):
        frames = gray.reshape(-1, 1, 288, 512).expand(-1, 3, -1, -1).contiguous()
        layer = self.pose.model[0].conv
        replica = getattr(self, "_tracking_stem", None)
        if replica is None:
            stem = layer(frames)
        else:
            stem = F.conv2d(frames, replica, bias=None, stride=layer.stride, padding=layer.padding)
        return self.tracking(stem)

    @torch.inference_mode()
    def detections(self, frames, *, confidence=.25, iou=.45, roles=("players", "actions", "auxiliary"),
                   primary_visible=None, apply_ball_gate=False):
        if not frames:
            return []
        device = next(self.parameters()).device
        transform = LetterBox((640,640), auto=len({im.shape for im in frames}) == 1, stride=32)
        batch = np.stack([transform(image=im)[:, :, ::-1].transpose(2,0,1) for im in frames])
        tensor = torch.as_tensor(np.ascontiguousarray(batch), device=device, dtype=torch.float32).div_(255)
        maps = self.pyramid(tensor)
        rows = [{} for _ in frames]
        active = {"players": (self.pose.model[-1], ("player",)), "actions": (self.action, ACTION_NAMES),
                  "auxiliary": (self.auxiliary, ("ball",))}
        for role in roles:
            head, names = active[role]
            indices = list(range(len(frames)))
            if role == "auxiliary" and primary_visible is not None:
                indices = [i for i in indices if not primary_visible[i] and
                           not any(item["class"] == "ball" for item in rows[i]["actions"])]
                for row in rows:
                    row["auxiliary"] = []
            if not indices:
                continue
            head_maps = maps
            if len(indices) != len(frames):
                head_maps = (maps.subset(indices) if hasattr(maps, "subset") else
                             [level[indices] for level in maps])
            raw = getattr(head, "forward_inference", head)(head_maps)[0]
            prototypes = None
            if isinstance(raw, tuple):
                raw, prototypes = raw
            detections = non_max_suppression(raw, confidence, iou, nc=len(names))
            for position, (i, boxes) in enumerate(zip(indices, detections)):
                row, frame = rows[i], frames[i]
                if prototypes is not None and len(boxes):
                    # Match Ultralytics SegmentationPredictor: proposals with empty
                    # masks are removed before the deployed detector returns boxes.
                    masks = process_mask(prototypes[position], boxes[:, 6:], boxes[:, :4],
                                         tensor.shape[2:], upsample=True)
                    boxes = boxes[masks.amax((-2, -1)) > 0]
                scale_boxes(tensor.shape[2:], boxes[:, :4], frame.shape)
                if role == "players":
                    kpts = boxes[:, 6:].reshape(-1, 17, 3)
                    scale_coords(tensor.shape[2:], kpts, frame.shape)
                entries = []
                for idx, coords in enumerate(boxes[:, :6].cpu().tolist()):
                    cls = int(coords[5])
                    if apply_ball_gate and role == "actions" and names[cls] == "ball" and coords[4] < self.action_ball_threshold:
                        continue
                    item = {"xyxy": coords[:4], "confidence": coords[4], "class_id": cls, "class": names[cls]}
                    if role == "players":
                        item["keypoints"] = kpts[idx].cpu().tolist()
                    entries.append(item)
                row[role] = entries
        return rows

    @torch.inference_mode()
    def track_frames(self, frames_bgr):
        tracks = []
        device = self.tracking.readout.weight.device
        for start in range(0, len(frames_bgr), 9):
            frames = frames_bgr[start:start+9]
            grays = preprocess_frames(frames)
            if not self.last_grays:
                self.last_grays = [grays[0]] * 9
            self.last_grays = (self.last_grays + grays)[-9:]
            sequence = torch.as_tensor(np.stack(self.last_grays)[None], device=device)
            maps = self.heatmaps(sequence).cpu().numpy()
            predictions = postprocess_heatmap_output(maps)[-len(frames):]
            for frame, (visible, x, y), heat in zip(frames, predictions, maps[0, -len(frames):]):
                h, w = frame.shape[:2]
                px, py = (int(x*w/512), int(y*h/288)) if visible else (-1, -1)
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                radius = estimate_ball_radius(self.previous_gray, gray, px, py, self.radius_state)[0] if visible else 0
                self.previous_gray = gray
                tracks.append({"Visibility":int(visible), "X":px, "Y":py, "Radius":int(radius),
                               "Confidence":float(heat.max())})
        return tracks

    @torch.inference_mode()
    def predict(self, frames_bgr):
        output = []
        for start in range(0, len(frames_bgr), 9):
            frames = frames_bgr[start:start+9]
            tracks = self.track_frames(frames)
            rows = self.detections(frames, primary_visible=[track["Visibility"] for track in tracks],
                                   apply_ball_gate=True)
            output.extend(dict(row, track=track) for row,track in zip(rows,tracks,strict=True))
        return output
