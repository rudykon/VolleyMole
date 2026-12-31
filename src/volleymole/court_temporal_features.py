"""High-rate motion features from the same trained court pyramid used for spatial evidence."""
import cv2
import numpy as np
import torch
from torch.nn import functional as F


@torch.inference_mode()
def encode_court_motion(court, frames, batch_size=16):
    device = next(court.parameters()).device
    batches = []
    for start in range(0, len(frames), batch_size):
        rgb = np.stack([cv2.resize(cv2.cvtColor(im, cv2.COLOR_BGR2RGB), (384, 224))
                        for im in frames[start:start + batch_size]])
        x = torch.as_tensor(rgb, device=device).permute(0, 3, 1, 2).float() / 255
        with torch.autocast(device.type, dtype=torch.float16, enabled=device.type == 'cuda'):
            pyramid = court.pyramid(x)
            adapted = court.action.features(pyramid)
            raw = court.action.head.forward_head(adapted, **court.action.head.one2many)
        # Pool before temporal aggregation. Frame identity and native order are preserved.
        scales = [F.adaptive_avg_pool2d(f.float(), (2, 3)).flatten(1) for f in adapted]
        scores = raw['scores'].float().sigmoid()
        center = 0
        for feature in adapted:
            height, width = feature.shape[-2:]
            count = height * width
            grid = scores[:, :, center:center + count].reshape(len(x), 6, height, width)
            scales.append(F.adaptive_max_pool2d(grid, (2, 4)).flatten(1))
            center += count
        batches.append(torch.cat(scales, dim=1).half().cpu().numpy())
    return np.concatenate(batches)
