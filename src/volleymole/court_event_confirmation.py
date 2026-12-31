"""Motion confirmation of spike/block proposals in a short, timestamped video window."""
import cv2
import numpy as np

LABELS = ("block", "spike")


def overlap(box, other):
    width = max(0., min(box[2],other[2]) - max(box[0],other[0]))
    height = max(0., min(box[3],other[3]) - max(box[1],other[1]))
    area = (box[2]-box[0])*(box[3]-box[1]) + (other[2]-other[0])*(other[3]-other[1])
    return width*height / max(1., area-width*height)


def match_player(box, players):
    if not players:
        return None
    scores = [overlap(box, p["xyxy"]) for p in players]
    idx = int(np.argmax(scores))
    return players[idx] if scores[idx] > .15 else None


def normalized_joint_motion(current, other):
    if current is None or other is None:
        return None
    a, b = np.asarray(current["keypoints"]), np.asarray(other["keypoints"])
    visible = (a[:, 2] > .35) & (b[:, 2] > .35)
    if visible.sum() < 4:
        return None
    displacements = np.linalg.norm(a[visible, :2] - b[visible, :2], axis=1)
    return float(np.quantile(displacements, .80) / max(8., current["xyxy"][3]-current["xyxy"][1]))


def window_observations(frames, times, rows):
    times = np.asarray(times, dtype=float)
    if len(frames) != len(times) or len(frames) != len(rows):
        raise ValueError("Expected one timestamp and detection row for every frame")
    if not np.isfinite(times).all() or np.any(np.diff(times) <= 0):
        raise ValueError("Frame times must be finite and strictly increasing")
    gray = [cv2.cvtColor(cv2.resize(im, (384,216)), cv2.COLOR_BGR2GRAY) for im in frames]
    observations = []
    for i, frame_result in enumerate(rows):
        j = max(0, int(np.searchsorted(times, times[i]-.15)))
        if j == i or times[i] - times[j] < .06:
            j = min(len(times)-1, int(np.searchsorted(times, times[i]+.15)))
        changes = cv2.absdiff(gray[i], gray[j])
        height, width = frames[i].shape[:2]
        for action in frame_result["actions"]:
            if action["class"] not in LABELS or action["confidence"] < .4:
                continue
            box = action["xyxy"]
            coords = (np.asarray(box) * [384/width, 216/height, 384/width, 216/height]).astype(int)
            x,y,u,v = coords.clip(min=0)
            patch = changes[y:max(y+1,v), x:max(x+1,u)]
            moving = float((patch>15).mean()) if patch.size else None
            player = match_player(box, frame_result["players"])
            previous = match_player(player["xyxy"], rows[j]["players"]) if player else None
            joint = normalized_joint_motion(player, previous) if j != i else None
            observations.append({"t":float(times[i]), "label":action["class"],
                                 "confidence":action["confidence"], "moving_pixels":moving, "joint_distance":joint})
    return observations


def confirmed_labels(observations, *, filter_stationary):
    last_seen = {}
    confirmed = set()
    for action in observations:
        if action["confidence"] < .4:
            continue
        movement, joints = action["moving_pixels"], action["joint_distance"]
        if filter_stationary and movement is not None and joints is not None and movement < .50 and joints < .12:
            continue
        label, time = action["label"], action["t"]
        if label in last_seen and 0 < time - last_seen[label] <= .65:
            confirmed.add(label)
        last_seen[label] = time
    return sorted(confirmed)


def confirm_court_action_window(model, frames_bgr, times):
    """Compare two-frame confirmation with and without the stationary-player veto.

    Call with the original chronological frames of a two-second window centered on the proposed event.
    Single-frame boxes and raw scores are unaffected by this optional confirmation step.
    """
    rows = []
    for start in range(0, len(frames_bgr), 8):
        rows.extend(model.detections(frames_bgr[start:start+8], confidence=.075, roles=("actions","players")))
    observations = window_observations(frames_bgr, times, rows)
    return {"labels":list(LABELS), "unfiltered":confirmed_labels(observations, filter_stationary=False),
            "motion_confirmed":confirmed_labels(observations, filter_stationary=True),
            "observations":observations}
