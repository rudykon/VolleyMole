"""Native 30fps C2-smooth Pixar 3D skeletal diorama engine for VolleyMole (sunlit & kinetic).

Deterministic pure NumPy + OpenCV multi-layer 3D animation over a 720x580 stage:
1. Cinematic 3D perspective camera rig (dolly, truck pan, crane lift, perspective tilt,
   and damped contact-impact micro-shake) driving bespoke sunlit gym & pastel court scenes.
2. True Spine-2D / Live2D hierarchical Forward-Kinematics (FK) skeletal Pixar athlete rigs
   (24 articulated athlete rigs across 24 unique arenas — 12 sunlit + 12 kinetic, with 1-5
   role- & phase-calibrated teammates and opponents per scene and pixel-exact foreground net
   depth occlusion) driven by analytical C2-continuous cubic spline motion curves at native
   30fps — ZERO frame-to-frame tremor, ZERO face/torso distortion, ZERO pixel warping.
3. High-detail scene lighting & environmental interaction:
   - sunlit: live polished maple-floor athlete & ball reflections, cathedral window
     mullion god-rays, dual-depth golden dust bokeh, maple-floor underside bounce light
     on the 18-panel micro-pebble volleyball, golden contact shockwave & sparks.
   - kinetic: live pastel court ball drop shadow, multi-bubble Pixar cartoon clouds at
     takeoff/dig/slide, bouncy 3D ellipsoid vinyl volleyball with soft subsurface sheen,
     6 Z-buffered glossy orbiting candy spheres & sparkling impact stars.
4. Real-time raytraced spinning 18-panel PBR volleyball mathematically ray-locked to
   kiss the athlete's exact FK-solved animated palm/forearms at frame 45.

All geometry and art assets are decorative studio art direction (never tracking evidence).
"""
from functools import lru_cache
import json
import math
from pathlib import Path
import cv2
import numpy as np
from PIL import Image

from .assets import asset_root
from .studio_3d_repertoire import (
    ALL_RIG_IDS,
    EPISODE_HERO_FLIP_X,
    EPISODE_HERO_RIG,
    EPISODE_NET_FILES as _EPISODE_NET_FILES,
    EPISODE_PROPORTION_CAL,
    EPISODE_RIM_RGB,
    EPISODE_SCENE_FILES as _EPISODE_SCENE_FILES,
    HERO_BEHIND_NET_EPISODES as _HERO_BEHIND_NET_EPISODES,
    HERO_CONTACT_OFFSETS,
    HERO_FLOOR_Y,
    SUITE_3D_EPISODES,
    SUITE_3D_NAMES,
    ball_delta_for_episode,
    ball_net_plane_z,
    camera_params_for_episode,
    cinema_camera_for_episode,
    episode_support_cast as _episode_support_cast,
    hero_motion_splines as _rig_motion_splines,
    select_episode_by_semantics as select_3d_episode,
)
from .studio_3d_uniforms import EPISODE_TEAM_UNIFORMS, recolor_rig_bones_premul


STAGE_W = 720
STAGE_H = 580
STUDIO3D_ASSETS = asset_root() / 'studio3d'


def studio_3d_asset_paths(style):
    """Return all 3D episode scenes, net occlusion masks, rig metadata, and layered bone PNG dependencies."""
    if style not in SUITE_3D_NAMES:
        return []
    candidates = [STUDIO3D_ASSETS / 'rigs.json']
    for ep in SUITE_3D_EPISODES[style]:
        candidates.append(STUDIO3D_ASSETS / _EPISODE_SCENE_FILES[ep])
        if ep in _EPISODE_NET_FILES:
            candidates.append(STUDIO3D_ASSETS / _EPISODE_NET_FILES[ep])
    for rig_id in ALL_RIG_IDS.get(style, ()):
        rig_dir = STUDIO3D_ASSETS / f'{rig_id}_rig'
        if rig_dir.is_dir():
            candidates.extend(sorted(rig_dir.glob('*.png')))
    return [p for p in candidates if p.is_file()]


def _smoothstep(edge0, edge1, x):
    span = edge1 - edge0
    if abs(span) < 1e-6:
        return (x >= edge0).astype(np.float32)
    t = np.clip((x - edge0) / span, 0.0, 1.0)
    return t * t * (3.0 - 2.0 * t)


def _srgb_to_linear(rgb):
    arr = np.asarray(rgb, dtype=np.float32) / 255.0
    return np.where(arr <= 0.04045, arr / 12.92, np.power(np.maximum(arr + 0.055, 0.0) / 1.055, 2.4))


def _linear_to_srgb(lin):
    lin = np.clip(lin, 0.0, 1.0)
    return np.where(lin <= 0.0031308, lin * 12.92, 1.055 * np.power(lin, 1.0 / 2.4) - 0.055)


def _light_shoulder(x):
    x = np.maximum(x, 0.0)
    return np.clip(x / (1.0 + 0.14 * np.maximum(x - 0.78, 0.0)), 0.0, 1.0)


def _inv_light_shoulder(y):
    y = np.clip(np.asarray(y, dtype=np.float32), 0.0, 0.996)
    return np.where(y <= 0.78, y, y * (1.0 - 0.14 * 0.78) / np.maximum(1.0 - 0.14 * y, 1e-4))


def _rot_xyz(yaw, pitch, roll):
    cy, sy = math.cos(yaw), math.sin(yaw)
    cp, sp = math.cos(pitch), math.sin(pitch)
    cr, sr = math.cos(roll), math.sin(roll)
    ry = np.array([[cy, 0.0, sy], [0.0, 1.0, 0.0], [-sy, 0.0, cy]], dtype=np.float32)
    rx = np.array([[1.0, 0.0, 0.0], [0.0, cp, -sp], [0.0, sp, cp]], dtype=np.float32)
    rz = np.array([[cr, -sr, 0.0], [sr, cr, 0.0], [0.0, 0.0, 1.0]], dtype=np.float32)
    return (ry @ rx @ rz).astype(np.float32)


def _normalize(v):
    vx, vy, vz = v[..., 0:1], v[..., 1:2], v[..., 2:3]
    inv = 1.0 / np.sqrt(np.maximum(vx * vx + vy * vy + vz * vz, 1e-12))
    return v * inv


def _dot3_vec(rd, vec):
    return rd[..., 0] * float(vec[0]) + rd[..., 1] * float(vec[1]) + rd[..., 2] * float(vec[2])


def _ring_basis(normal):
    normal = _normalize(np.asarray(normal, dtype=np.float32))
    ref_up = (np.array([0.0, 1.0, 0.0], dtype=np.float32) if abs(float(normal[1])) < 0.9
              else np.array([1.0, 0.0, 0.0], dtype=np.float32))
    u_axis = _normalize(np.cross(ref_up, normal))
    v_axis = np.cross(normal, u_axis)
    return normal, u_axis, v_axis


@lru_cache(maxsize=4)
def _base_grid(w=STAGE_W, h=STAGE_H):
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    sx = (xx - (w - 1) * 0.5) / (h * 0.5)
    sy = ((h - 1) * 0.5 - yy) / (h * 0.5)
    top_fade = _smoothstep(0.0, 54.0, yy)
    bot_fade = _smoothstep(0.0, 54.0, (h - 1) - yy)
    side_fade = _smoothstep(0.0, 32.0, xx) * _smoothstep(0.0, 32.0, (w - 1) - xx)
    edge_mask = (top_fade * bot_fade).astype(np.float32)
    scene_mask = (
        _smoothstep(8.0, 70.0, yy)
        * _smoothstep(8.0, 70.0, (h - 1) - yy)
        * _smoothstep(0.0, 48.0, xx)
        * _smoothstep(0.0, 48.0, (w - 1) - xx)
    ).astype(np.float32)
    atmo_mask = (
        _smoothstep(18.0, 104.0, yy)
        * _smoothstep(18.0, 104.0, (h - 1) - yy)
        * side_fade
    ).astype(np.float32)
    return sx, sy, edge_mask, scene_mask, atmo_mask


@lru_cache(maxsize=32)
def _load_scene_rgb(episode):
    fname = _EPISODE_SCENE_FILES.get(episode, f'{episode}_scene.png')
    path = STUDIO3D_ASSETS / fname
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert('RGB'), dtype=np.uint8)


@lru_cache(maxsize=32)
def _load_net_overlay_rgba(episode):
    fname = _EPISODE_NET_FILES.get(episode)
    if not fname:
        return None
    path = STUDIO3D_ASSETS / fname
    if not path.is_file():
        return None
    with Image.open(path) as im:
        return np.asarray(im.convert('RGBA'), dtype=np.uint8)


@lru_cache(maxsize=2)
def _load_rigs_meta():
    path = STUDIO3D_ASSETS / 'rigs.json'
    if not path.is_file():
        return {}
    return json.loads(path.read_text(encoding='utf-8'))


@lru_cache(maxsize=96)
def _load_rig_bones_premul(rig_or_episode, uniform_id=None):
    """Load premultiplied float32 RGBA bone layers once per (rig, team_uniform), including torso_flip."""
    rig_id = EPISODE_HERO_RIG.get(rig_or_episode, rig_or_episode)
    meta = _load_rigs_meta().get(rig_id)
    if not meta:
        return None
    bones = {}
    for b in meta['bones']:
        p = STUDIO3D_ASSETS / b['file']
        if not p.is_file():
            return None
        with Image.open(p) as im:
            arr = np.asarray(im.convert('RGBA'), dtype=np.uint8)
        a_src = arr[:, :, 3:4].astype(np.float32) / 255.0
        premul = np.concatenate((arr[:, :, :3].astype(np.float32) * a_src, a_src * 255.0), axis=2)
        bones[b['name']] = premul
    flip_torso_p = STUDIO3D_ASSETS / f'{rig_id}_rig/torso_flip.png'
    if flip_torso_p.is_file():
        with Image.open(flip_torso_p) as im:
            arr = np.asarray(im.convert('RGBA'), dtype=np.uint8)
        a_src = arr[:, :, 3:4].astype(np.float32) / 255.0
        bones['torso_flip'] = np.concatenate((arr[:, :, :3].astype(np.float32) * a_src, a_src * 255.0), axis=2)
    return recolor_rig_bones_premul(rig_id, bones, uniform_id)


def _mat_translate(tx, ty):
    return np.array([[1.0, 0.0, tx], [0.0, 1.0, ty], [0.0, 0.0, 1.0]], dtype=np.float64)


def _mat_rot_around(px, py, deg):
    rad = math.radians(deg)
    c, s = math.cos(rad), math.sin(rad)
    r = np.array([[c, -s, 0.0], [s, c, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
    return _mat_translate(px, py) @ r @ _mat_translate(-px, -py)


def _evaluate_actor_state(rig_id, splines, index, floor_px_y, *, flip_x=False, shake_xy=(0.0, 0.0)):
    """Solve exact C2-smooth 2D FK world matrices (with optional flip_x mirroring) for any rig at index 0..89."""
    rig_meta = _load_rigs_meta().get(rig_id)
    if not rig_meta:
        return None
    t_norm = float(index) / 89.0

    cx = float(splines['cx'](t_norm)) + float(shake_xy[0]) * 0.45
    cy = float(splines['cy'](t_norm)) + float(shake_xy[1]) * 0.45
    iso_scale = float(splines['scale'](t_norm))
    sx_scale = -iso_scale if flip_x else iso_scale

    rp = rig_meta['root_pivot']
    root_mat = _mat_translate(cx, cy) @ np.diag([sx_scale, iso_scale, 1.0]) @ _mat_translate(-rp[0], -rp[1])
    by_name = {b['name']: b for b in rig_meta['bones']}
    world = {}

    def get_world(name):
        if name in world:
            return world[name]
        b = by_name[name]
        p_mat = root_mat if b['parent'] is None else get_world(b['parent'])
        if 'aim_target_bone' in b:
            t_mat = get_world(b['aim_target_bone'])
            piv = np.array([b['pivot'][0], b['pivot'][1], 1.0], dtype=np.float64)
            tgt = np.array([b['aim_target_local'][0], b['aim_target_local'][1], 1.0], dtype=np.float64)
            tgt_in_p = np.linalg.inv(p_mat) @ (t_mat @ tgt)
            v0 = tgt[:2] - piv[:2]
            v1 = tgt_in_p[:2] - piv[:2]
            ang0 = math.atan2(v0[1], v0[0])
            ang1 = math.atan2(v1[1], v1[0])
            len_ratio = float(np.clip(np.linalg.norm(v1) / max(1e-5, np.linalg.norm(v0)), 0.82, 1.15))
            c0, s0 = math.cos(-ang0), math.sin(-ang0)
            c1, s1 = math.cos(ang1), math.sin(ang1)
            r0 = np.array([[c0, -s0, 0.0], [s0, c0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            sc = np.array([[len_ratio, 0.0, 0.0], [0.0, 1.0, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            r1 = np.array([[c1, -s1, 0.0], [s1, c1, 0.0], [0.0, 0.0, 1.0]], dtype=np.float64)
            loc = _mat_translate(piv[0], piv[1]) @ r1 @ sc @ r0 @ _mat_translate(-piv[0], -piv[1])
            world[name] = p_mat @ loc
        else:
            ang = float(splines[name](t_norm)) if name in splines else 0.0
            world[name] = p_mat @ _mat_rot_around(b['pivot'][0], b['pivot'][1], ang)
        return world[name]

    for b in rig_meta['bones']:
        get_world(b['name'])

    c_bone = rig_meta['contact_bone']
    c_loc = rig_meta['contact_local']
    c_pt = world[c_bone] @ np.array([c_loc[0], c_loc[1], 1.0], dtype=np.float64)
    rest_foot_off = float(rig_meta['rest_foot_y'] - rp[1])
    foot_stage_y = cy + rest_foot_off * iso_scale * (0.90 if rig_id in ('kinetic_dive', 'sunlit_dive') else 0.94)
    return {
        'episode': rig_id,
        'rig_id': rig_id,
        'rig_meta': rig_meta,
        'world': world,
        'cx': cx,
        'cy': cy,
        'iso_scale': iso_scale,
        'flip_x': bool(flip_x),
        'floor_px_y': float(floor_px_y),
        'foot_stage_y': foot_stage_y,
        'contact_stage_xy': (float(c_pt[0]), float(c_pt[1])),
    }


def _evaluate_rig_state(episode, index, shake_xy=(0.0, 0.0)):
    """Solve exact C2-smooth 2D FK world matrices, contact point & foot altitude for frame index 0..89."""
    rig_id = EPISODE_HERO_RIG.get(episode, episode)
    floor_px_y = HERO_FLOOR_Y.get(episode, 450.0)
    flip_x = episode in EPISODE_HERO_FLIP_X
    return _evaluate_actor_state(rig_id, _rig_motion_splines(episode), index, floor_px_y, flip_x=flip_x, shake_xy=shake_xy)


def _render_rig_rgba(episode, rig_state, uniform_id=None):
    """Composite all rigid layered FK bones onto 720x580 RGBA via premultiplied cv2.warpAffine."""
    if rig_state is None:
        return None
    rig_id = rig_state.get('rig_id', EPISODE_HERO_RIG.get(episode, episode))
    bones_premul = _load_rig_bones_premul(rig_id, uniform_id)
    if bones_premul is None:
        return None
    rig_meta = rig_state['rig_meta']
    world = rig_state['world']
    use_flip_torso = bool(rig_state.get('flip_x', False)) and ('torso_flip' in bones_premul)
    canvas = np.zeros((STAGE_H, STAGE_W, 4), dtype=np.float32)
    for b in rig_meta['bones']:
        name = b['name']
        tex = bones_premul['torso_flip'] if (use_flip_torso and name == 'torso') else bones_premul[name]
        off_x, off_y = b['offset']
        m_part = (world[name] @ _mat_translate(off_x, off_y))[:2, :].astype(np.float32)
        warped = cv2.warpAffine(
            tex, m_part, (STAGE_W, STAGE_H),
            flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
        )
        wa = np.clip(warped[:, :, 3:4] / 255.0, 0.0, 1.0)
        canvas[:, :, :3] = warped[:, :, :3] + canvas[:, :, :3] * (1.0 - wa)
        canvas[:, :, 3:4] = wa + canvas[:, :, 3:4] * (1.0 - wa)

    out_a = np.clip(canvas[:, :, 3:4], 0.0, 1.0)
    out_rgb = np.where(out_a > 1e-4, canvas[:, :, :3] / np.maximum(out_a, 1e-4), 0.0)
    return np.dstack((np.clip(out_rgb, 0.0, 255.0), np.clip(out_a * 255.0, 0.0, 255.0))).astype(np.uint8)


def _impact_shake(style, index, contact_f=45):
    """Subtle damped cinema spring micro-shake triggered strictly after impact contact!"""
    if index <= contact_f or index > contact_f + 14:
        return 0.0, 0.0
    dt = (index - contact_f) / 30.0
    amp = (2.6 if style == 'sunlit' else 2.1) * math.exp(-dt * 11.5)
    dx = amp * math.sin(dt * 52.0)
    dy = amp * 0.85 * math.cos(dt * 44.0)
    return dx, dy


def _pixel_to_world_point(px, py, cam_pos, target, depth, fov_tan=0.34):
    """Exact inverse camera projection mapping a 720x580 stage pixel to a 3D world point."""
    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    fwd = target - cam_pos
    fwd = fwd / max(1e-6, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right = right / max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    sx = (float(px) - (STAGE_W - 1) * 0.5) / (STAGE_H * 0.5)
    sy = ((STAGE_H - 1) * 0.5 - float(py)) / (STAGE_H * 0.5)
    ray = fwd + (sx * fov_tan) * right + (sy * fov_tan) * up
    ray = ray / max(1e-6, float(np.linalg.norm(ray)))
    t_hit = float(depth) / max(1e-4, float(np.dot(ray, fwd)))
    return (cam_pos + t_hit * ray).astype(np.float32)


def _world_to_pixel(pt, cam_pos, target, fov_tan=0.34):
    """Project a 3D world point onto 720x580 stage pixel coordinates."""
    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    fwd = target - cam_pos
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    right = np.cross(fwd, np.array([0.0, 1.0, 0.0], dtype=np.float32))
    right /= max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rel = np.asarray(pt, dtype=np.float32) - cam_pos
    depth = max(0.4, float(np.dot(rel, fwd)))
    sx = float(np.dot(rel, right)) / (depth * fov_tan)
    sy = float(np.dot(rel, up)) / (depth * fov_tan)
    px = sx * (STAGE_H * 0.5) + (STAGE_W - 1) * 0.5
    py = (STAGE_H - 1) * 0.5 - sy * (STAGE_H * 0.5)
    return px, py, depth


def _scene_camera_homography(episode, sw, sh, t_norm, t_sec, shake_xy):
    """Compute exact 3x3 perspective homography shared by scene backdrop and foreground net mask."""
    zoom, pan_x, pan_y, tilt = camera_params_for_episode(episode, sw, sh, t_norm, t_sec, shake_xy)

    target_aspect = STAGE_W / STAGE_H
    win_h = sh / zoom
    win_w = win_h * target_aspect
    if win_w > sw * 0.96:
        win_w = sw * 0.96
        win_h = win_w / target_aspect

    cx = float(np.clip(sw * (0.5 + pan_x), win_w * 0.5 + 2, sw - win_w * 0.5 - 2))
    cy = float(np.clip(sh * (0.5 + pan_y), win_h * 0.5 + 2, sh - win_h * 0.5 - 2))
    half_w, half_h = win_w * 0.5, win_h * 0.5
    top_dx, bot_dx = half_w * tilt, -half_w * tilt
    src_pts = np.array([
        [cx - half_w + top_dx, cy - half_h],
        [cx + half_w + top_dx, cy - half_h],
        [cx + half_w + bot_dx, cy + half_h],
        [cx - half_w + bot_dx, cy + half_h],
    ], dtype=np.float32)
    dst_pts = np.array([[0, 0], [STAGE_W, 0], [STAGE_W, STAGE_H], [0, STAGE_H]], dtype=np.float32)
    return cv2.getPerspectiveTransform(src_pts, dst_pts)


def _animate_scene_backdrop(style, episode, t_norm, t_sec, shake_xy, bg_lin, scene_mask, *, return_mat=False):
    """Apply bespoke per-episode 3D camera dolly, pan, crane lift, tilt & damped impact micro-shake."""
    raw = _load_scene_rgb(episode)
    if raw is None:
        empty = np.broadcast_to(bg_lin, (STAGE_H, STAGE_W, 3)).copy()
        return (empty, None) if return_mat else empty
    sh, sw = raw.shape[:2]
    mat = _scene_camera_homography(episode, sw, sh, t_norm, t_sec, shake_xy)
    warped = cv2.warpPerspective(raw, mat, (STAGE_W, STAGE_H), flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101)

    lin = _srgb_to_linear(warped)
    if style == 'sunlit':
        lin = lin * np.array([1.02, 1.00, 0.97], dtype=np.float32)
        scene_hdr = _inv_light_shoulder(np.clip(lin, 0.0, 0.99))
    else:
        scene_hdr = _inv_light_shoulder(np.clip(lin, 0.0, 0.992))

    base = np.broadcast_to(bg_lin, (STAGE_H, STAGE_W, 3)).copy()
    m = scene_mask[..., None]
    out = base * (1.0 - m) + scene_hdr * m
    return (out, mat) if return_mat else out


def _apply_unified_cinema_camera(world_hdr, style, episode, t_norm, t_sec, bg_lin, scene_mask):
    """Apply unified C2-smooth 5-DOF cinema camera (zoom, pan, crane, dutch roll, pitch keystone)
    cohesively to the entire 3D world (arena + net + athletes + ball + reflections) with zero foot-sliding."""
    zoom, pan_x, pan_y, roll_deg, pitch_tilt, _ = cinema_camera_for_episode(episode, t_norm, t_sec)
    hw = (STAGE_W * 0.5) / max(1.0, zoom)
    hh = (STAGE_H * 0.5) / max(1.0, zoom)
    hw_top = hw * (1.0 - pitch_tilt)
    hw_bot = hw * (1.0 + pitch_tilt)
    local = np.array([
        [-hw_top, -hh],
        [hw_top, -hh],
        [hw_bot, hh],
        [-hw_bot, hh],
    ], dtype=np.float32)

    rad = math.radians(roll_deg)
    c, s = math.cos(rad), math.sin(rad)
    rot = np.array([[c, -s], [s, c]], dtype=np.float32)
    pts = local @ rot.T

    if style == 'sunlit':
        # Guarantee all 4 rolled/keystoned camera corners stay strictly inside the full-bleed gym frame
        max_x = float(np.max(np.abs(pts[:, 0])))
        max_y = float(np.max(np.abs(pts[:, 1])))
        fit = min(1.0, (STAGE_W * 0.5 - 2.0) / max(1.0, max_x), (STAGE_H * 0.5 - 2.0) / max(1.0, max_y))
        pts = pts * fit
        min_rx, max_rx = float(pts[:, 0].min()), float(pts[:, 0].max())
        min_ry, max_ry = float(pts[:, 1].min()), float(pts[:, 1].max())
        cx = float(np.clip(STAGE_W * (0.5 + pan_x), -min_rx + 1.0, STAGE_W - 1.0 - max_rx))
        cy = float(np.clip(STAGE_H * (0.5 + pan_y), -min_ry + 1.0, STAGE_H - 1.0 - max_ry))
    else:
        cx = float(STAGE_W * (0.5 + pan_x))
        cy = float(STAGE_H * (0.5 + pan_y))

    src_pts = pts + np.array([cx, cy], dtype=np.float32)
    dst_pts = np.array([[0.0, 0.0], [STAGE_W, 0.0], [STAGE_W, STAGE_H], [0.0, STAGE_H]], dtype=np.float32)
    mat = cv2.getPerspectiveTransform(src_pts, dst_pts)
    warped = cv2.warpPerspective(
        world_hdr, mat, (STAGE_W, STAGE_H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE,
    )
    base = np.broadcast_to(bg_lin, (STAGE_H, STAGE_W, 3))
    m = scene_mask[..., None]
    return base * (1.0 - m) + warped * m


def _composite_foreground_net(hdr, style, episode, cam_mat, scene_mask):
    """Composite true foreground volleyball net mesh & poles IN FRONT of a blocker behind the net!"""
    if cam_mat is None:
        return
    net_rgba = _load_net_overlay_rgba(episode)
    if net_rgba is None:
        return
    a_src = net_rgba[:, :, 3:4].astype(np.float32) / 255.0
    premul = np.concatenate((net_rgba[:, :, :3].astype(np.float32) * a_src, a_src * 255.0), axis=2)
    warped = cv2.warpPerspective(
        premul, cam_mat, (STAGE_W, STAGE_H),
        flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0),
    )
    wa = np.clip(warped[:, :, 3] / 255.0, 0.0, 1.0) * scene_mask
    vis = wa > 0.01
    if not np.any(vis):
        return
    rgb_unpre = np.clip(warped[:, :, :3] / np.maximum(warped[:, :, 3:4] / 255.0, 1e-4), 0.0, 255.0)
    n_lin = _srgb_to_linear(rgb_unpre[vis])
    if style == 'sunlit':
        n_lin = n_lin * np.array([1.02, 1.00, 0.97], dtype=np.float32)
    n_hdr = _inv_light_shoulder(np.clip(n_lin, 0.0, 0.992))
    m_v = wa[vis, None]
    hdr[vis] = hdr[vis] * (1.0 - m_v) + n_hdr * m_v


def _add_sunlit_floor_reflection(hdr, placed_rgba, floor_px_y, sy_grid):
    """Render polished parquet wood-floor specular reflection beneath the sunlit athlete."""
    alpha = placed_rgba[:, :, 3].astype(np.float32) / 255.0
    if not np.any(alpha > 0.05):
        return
    fy = float(floor_px_y)
    aff_refl = np.array([[1.0, 0.0, 0.0], [0.0, -0.52, 1.52 * fy]], dtype=np.float32)
    refl_rgba = cv2.warpAffine(placed_rgba, aff_refl, (STAGE_W, STAGE_H), flags=cv2.INTER_LINEAR,
                               borderMode=cv2.BORDER_CONSTANT, borderValue=(0, 0, 0, 0))
    ra = refl_rgba[:, :, 3].astype(np.float32) / 255.0
    dist_below = np.maximum(0.0, sy_grid - fy)
    plank_sheen = 0.88 + 0.12 * np.sin(sy_grid * 0.55)
    floor_gate = _smoothstep(fy - 4.0, fy + 6.0, sy_grid) * np.exp(-dist_below / 44.0) * plank_sheen
    mask = cv2.GaussianBlur(ra, (11, 11), 3.2) * floor_gate * 0.19
    vis = mask > 0.004
    if np.any(vis):
        blurred_rgb = cv2.GaussianBlur(refl_rgba[:, :, :3], (9, 9), 2.5)
        r_lin = _srgb_to_linear(blurred_rgb[vis]) * np.array([1.06, 0.96, 0.82], dtype=np.float32)
        r_hdr = _inv_light_shoulder(np.clip(r_lin, 0.0, 0.96))
        m_v = mask[vis, None]
        hdr[vis] = hdr[vis] * (1.0 - m_v) + r_hdr * m_v


def _add_ball_floor_shadow_and_reflection(hdr, style, ball_center, cam_pos, target, floor_px_y, sx_grid, sy_grid, prop_ratio=0.60):
    """Project the live 3D volleyball onto the court floor to cast a real dynamic drop shadow & reflection!"""
    bpx, bpy, _ = _world_to_pixel(ball_center, cam_pos, target)
    alt = max(12.0, float(floor_px_y - bpy))
    sc = float(np.clip(prop_ratio, 0.45, 1.0))
    rx = (26.0 + alt * 0.10) * sc
    ry = (8.0 + alt * 0.030) * sc
    sh_cx = bpx + (16.0 if style == 'sunlit' else 6.0)
    sh_cy = floor_px_y + (2.0 if style == 'sunlit' else -4.0)
    d2 = ((sx_grid - sh_cx) / rx) ** 2 + ((sy_grid - sh_cy) / ry) ** 2
    gate = _smoothstep(floor_px_y - 45.0, floor_px_y - 6.0, sy_grid) * _smoothstep(565.0, 520.0, sy_grid)
    sh = np.exp(-d2 * 1.45) * gate * (0.28 / (1.0 + alt * 0.006))
    hdr *= (1.0 - sh[..., None])
    if style == 'sunlit':
        refl_cy = floor_px_y + min(42.0, alt * 0.16)
        rd2 = ((sx_grid - bpx) / (rx * 0.85)) ** 2 + ((sy_grid - refl_cy) / (ry * 1.1)) ** 2
        glow = np.exp(-rd2 * 1.3) * _smoothstep(floor_px_y - 2.0, floor_px_y + 10.0, sy_grid) * (0.14 / (1.0 + alt * 0.008))
        hdr += glow[..., None] * np.array([1.15, 0.82, 0.30], dtype=np.float32)


def _add_kinetic_cartoon_puffs(hdr, episode, index, floor_px_y, cx, sx_grid, sy_grid):
    """Render layered multi-bubble Pixar tactile cartoon clouds anchored at each episode's exact court spot!"""
    def draw_puff_cluster(base_x, base_y, p, fade, bubbles):
        for dx_o, dy_o, r0, r1, core_col in bubbles:
            px, py = base_x + dx_o * p, base_y + dy_o * p
            rad = r0 + (r1 - r0) * p
            d2 = (sx_grid - px) ** 2 + (sy_grid - py) ** 2
            cloud = np.exp(-d2 / (rad * rad)) * fade * 0.44
            hdr[:] += cloud[..., None] * np.array(core_col, dtype=np.float32)

    takeoff_x = {'kinetic_dive': 176.0, 'kinetic_spike': 266.0, 'kinetic_set': 320.0, 'kinetic_block': 320.0}.get(episode, cx)
    if 18 <= index <= 35:
        p = (index - 18) / 17.0
        fade = (1.0 - p) ** 1.35 * min(1.0, (index - 17) / 3.0)
        draw_puff_cluster(takeoff_x, floor_px_y - 4.0, p, fade, (
            (-18.0, -7.0, 9.0, 18.0, (1.05, 0.99, 0.92)),
            (-32.0, -14.0, 7.0, 14.0, (0.76, 0.98, 0.92)),
            (-10.0, -18.0, 6.0, 12.0, (1.08, 0.82, 0.74)),
            (-42.0, -5.0, 5.0, 10.0, (1.04, 0.96, 0.84)),
        ))

    if 60 <= index <= 77:
        p = (index - 60) / 17.0
        fade = (1.0 - p) ** 1.3 * min(1.0, (index - 59) / 3.0)
        draw_puff_cluster(cx - 18.0, floor_px_y - 2.0, p, fade, (
            (-14.0, -6.0, 8.0, 16.0, (1.04, 0.98, 0.92)),
            (-28.0, -12.0, 7.0, 13.0, (0.74, 0.96, 0.90)),
            (-6.0, -14.0, 5.0, 10.0, (1.06, 0.84, 0.76)),
        ))


def _composite_actor(hdr, style, rig_id, rig_state, index, contact_pulse, rim_rgb,
                     sx_grid, sy_grid, *, is_hero=False, episode=None, depth_dim=1.0, uniform_id=None):
    """Composite any FK-rigged Pixar athlete (hero or teammate/opponent) + grounded shadow & reflection."""
    placed = _render_rig_rgba(rig_id, rig_state, uniform_id=uniform_id)
    if placed is None:
        return None

    cx = float(rig_state['cx'])
    cy = float(rig_state['cy'])
    s = float(rig_state['iso_scale'])
    flip_x = bool(rig_state.get('flip_x', False))
    floor_px_y = float(rig_state['floor_px_y'])
    foot_stage_y = float(rig_state['foot_stage_y'])

    # 1. Sunlit parquet reflection (for every athlete on court!) or kinetic cartoon puffs (hero)
    if style == 'sunlit':
        _add_sunlit_floor_reflection(hdr, placed, floor_px_y, sy_grid)
    elif is_hero and episode is not None:
        _add_kinetic_cartoon_puffs(hdr, episode, index, floor_px_y, cx, sx_grid, sy_grid)

    # 2. Dynamic C2-smooth ground contact shadow scaled accurately to athlete size & altitude
    altitude = max(0.0, float(floor_px_y - foot_stage_y))
    size_ratio = s / (0.65 if style == 'sunlit' else 0.52)
    base_rx = (104.0 if rig_id in ('kinetic_dive', 'sunlit_dive') else (58.0 if style == 'kinetic' else 78.0)) * size_ratio
    sh_rx = max(24.0, base_rx * (1.0 + altitude * 0.0040))
    sh_ry = max(7.0, (12.0 if style == 'kinetic' else 15.0) * size_ratio * (1.0 + altitude * 0.0034))
    sh_off = (18.0 if rig_id in ('kinetic_dive', 'sunlit_dive') else 6.0) * (-1.0 if flip_x else 1.0)
    sh_cx = cx + sh_off
    sh_cy = floor_px_y + 2.0
    sh_d2 = ((sx_grid - sh_cx) / sh_rx) ** 2 + ((sy_grid - sh_cy) / sh_ry) ** 2
    sh_mask = np.exp(-sh_d2 * 1.55) * _smoothstep(floor_px_y - 56.0, floor_px_y - 6.0, sy_grid)
    sh_strength = (0.44 if is_hero else 0.38) / (1.0 + altitude * 0.011)
    hdr *= (1.0 - sh_mask[..., None] * sh_strength)

    # 3. Composite razor-crisp FK-rigged athlete + directional upper-body rim light
    alpha = placed[:, :, 3].astype(np.float32) / 255.0
    vis = alpha > 0.005
    if not np.any(vis):
        return None

    char_lin = _srgb_to_linear(placed[:, :, :3])
    if depth_dim < 0.995:
        # Subtle sunlit/pastel aerial perspective wash so far-court athletes blend organically in depth!
        atmo_tint = np.array([0.84, 0.72, 0.54], dtype=np.float32) if style == 'sunlit' else np.array([0.92, 0.90, 0.86], dtype=np.float32)
        wash = (1.0 - float(depth_dim)) * 0.55
        char_lin = char_lin * (1.0 - wash) + atmo_tint * wash
    edge_blur = cv2.GaussianBlur(alpha, (9, 9), 2.5)
    rim = np.clip(alpha - edge_blur, 0.0, 1.0) * 2.0
    upper_weight = _smoothstep(cy + 46.0 * s, cy - 165.0 * s, sy_grid)
    rim_gain = (0.15 + 0.62 * contact_pulse) if is_hero else (0.12 + 0.24 * contact_pulse)
    rim_col = np.asarray(rim_rgb, dtype=np.float32)
    char_hdr = _inv_light_shoulder(np.clip(char_lin, 0.0, 0.992))
    char_hdr = char_hdr + (rim * upper_weight * rim_gain)[..., None] * rim_col * 0.34
    a_v = alpha[vis, None]
    hdr[vis] = hdr[vis] * (1.0 - a_v) + char_hdr[vis] * a_v
    return (cx, cy, s)


def _place_rigged_character(hdr, style, episode, index, contact_pulse, rig_state, rim_rgb,
                            ball_center, cam_pos, target):
    """Backwards-compatible single-character helper wrapping _composite_actor."""
    sy_grid, sx_grid = np.mgrid[0:STAGE_H, 0:STAGE_W].astype(np.float32)
    _add_ball_floor_shadow_and_reflection(hdr, style, ball_center, cam_pos, target, float(rig_state['floor_px_y']), sx_grid, sy_grid)
    return _composite_actor(
        hdr, style, episode, rig_state, index, contact_pulse, rim_rgb,
        sx_grid, sy_grid, is_hero=True, episode=episode, depth_dim=1.0,
    )


def _camera_rays(cam_pos, target, fov_tan=0.34, sx=None, sy=None):
    if sx is None or sy is None:
        sx, sy, _, _, _ = _base_grid()
    cam_pos = np.asarray(cam_pos, dtype=np.float32)
    target = np.asarray(target, dtype=np.float32)
    fwd = target - cam_pos
    fwd /= max(1e-6, float(np.linalg.norm(fwd)))
    world_up = np.array([0.0, 1.0, 0.0], dtype=np.float32)
    right = np.cross(fwd, world_up)
    right /= max(1e-6, float(np.linalg.norm(right)))
    up = np.cross(right, fwd)
    rd = (
        fwd[None, None, :]
        + (sx * fov_tan)[..., None] * right[None, None, :]
        + (sy * fov_tan)[..., None] * up[None, None, :]
    )
    return cam_pos, _normalize(rd).astype(np.float32)


def _intersect_sphere(ro, rd, center, radius):
    oc = ro - center
    b = _dot3_vec(rd, oc)
    c = float(np.dot(oc, oc)) - radius * radius
    disc = b * b - c
    edge_dist = np.sqrt(np.maximum(b * b - c + 0.015, 0.0))
    aa = _smoothstep(-0.010, 0.010, disc / np.maximum(2.0 * radius * edge_dist + 0.08, 0.15))
    hit = disc > -0.014
    t = np.where(hit, -b - np.sqrt(np.maximum(disc, 0.0)), np.inf)
    hit = hit & (t > 0.05)
    return hit, t, np.where(hit, aa, 0.0)


def _intersect_ellipsoid(ro, rd, center, radii):
    inv_r = 1.0 / np.asarray(radii, dtype=np.float32)
    oc_s = (ro - center) * inv_r
    rd_s = rd * inv_r[None, None, :]
    a = np.sum(rd_s * rd_s, axis=-1)
    b = np.sum(rd_s * oc_s[None, None, :], axis=-1)
    c = float(np.dot(oc_s, oc_s)) - 1.0
    disc = b * b - a * c
    aa = _smoothstep(-0.018, 0.018, disc / np.maximum(2.0 * np.sqrt(np.maximum(a, 1e-4)), 0.25))
    hit = disc > -0.022
    t = np.where(hit, (-b - np.sqrt(np.maximum(disc, 0.0))) / np.maximum(a, 1e-6), np.inf)
    hit = hit & (t > 0.05)
    return hit, t, np.where(hit, aa, 0.0)


def _studio_hdri(dir_vec, style):
    dx, dy, dz = dir_vec[..., 0], dir_vec[..., 1], dir_vec[..., 2]
    if style == 'sunlit':
        sky = np.array([1.24, 1.08, 0.84], dtype=np.float32)
        gnd = np.array([0.58, 0.34, 0.15], dtype=np.float32)  # warm sunlit maple floor bounce!
        env = gnd * (0.5 - 0.5 * dy)[..., None] + sky * (0.5 + 0.5 * dy)[..., None]
        l1 = np.exp(-np.square(dx + 0.72) / 0.11 - np.square(dy - 0.52) / 0.14) * _smoothstep(-0.2, 0.4, dz)
        l2 = np.exp(-np.square(dx - 0.70) / 0.20 - np.square(dy - 0.22) / 0.20)
        return env * 0.55 + l1[..., None] * np.array([1.85, 1.54, 1.08], dtype=np.float32) + l2[..., None] * np.array([0.56, 0.78, 1.12], dtype=np.float32)
    # kinetic
    sky = np.array([1.16, 1.12, 1.08], dtype=np.float32)
    gnd = np.array([0.84, 0.68, 0.62], dtype=np.float32)  # warm pastel coral court bounce!
    env = gnd * (0.5 - 0.5 * dy)[..., None] + sky * (0.5 + 0.5 * dy)[..., None]
    l1 = np.exp(-np.square(dx + 0.52) / 0.14 - np.square(dy - 0.60) / 0.15) * _smoothstep(-0.2, 0.4, dz)
    l2 = np.exp(-np.square(dx - 0.64) / 0.16 - np.square(dy - 0.28) / 0.22)
    return env * 0.55 + l1[..., None] * np.array([1.40, 1.28, 1.18], dtype=np.float32) + l2[..., None] * np.array([0.52, 0.96, 0.88], dtype=np.float32)


def _volleyball_panels_and_normals(world_n, rot_mat, style):
    local = world_n @ rot_mat
    lx, ly, lz = local[..., 0], local[..., 1], local[..., 2]
    ax, ay, az = np.abs(lx), np.abs(ly), np.abs(lz)
    face = np.where((ax >= ay) & (ax >= az), 0, np.where(ay >= az, 1, 2))
    major = np.maximum(np.maximum(ax, ay), az)
    inv_major = 1.0 / np.maximum(major, 1e-5)
    u = np.where(face == 0, ly, np.where(face == 1, lz, lx)) * inv_major
    v = np.where(face == 0, lz, np.where(face == 1, lx, ly)) * inv_major
    u_bent = u + 0.045 * np.sin(v * math.pi) * (1.0 - u * u)
    lane = np.clip(np.floor((u_bent + 1.0) * 1.5).astype(np.int32), 0, 2)
    panel_id = (face + lane) % 3

    du_a, du_b, du_c = 1.0 - np.abs(u_bent), np.abs(u_bent - (1.0 / 3.0)), np.abs(u_bent + (1.0 / 3.0))
    su_a, su_b, su_c = -np.sign(u_bent), np.sign(u_bent - (1.0 / 3.0)), np.sign(u_bent + (1.0 / 3.0))
    use_b = (du_b < du_a) & (du_b <= du_c)
    use_c = (du_c < du_a) & (du_c < du_b)
    du = np.where(use_b, du_b, np.where(use_c, du_c, du_a))
    su = np.where(use_b, su_b, np.where(use_c, su_c, su_a))
    dv = 1.0 - np.abs(v)
    sv = -np.sign(v)
    seam_dist = np.minimum(du, dv)
    bevel_w = 0.072 if style == 'kinetic' else 0.046
    groove_w = 0.017 if style == 'kinetic' else 0.012
    gu = su * np.exp(-np.square(du / bevel_w)) * (0.52 if style == 'kinetic' else 0.36)
    gv = sv * np.exp(-np.square(dv / bevel_w)) * (0.52 if style == 'kinetic' else 0.36)

    tu_local = np.zeros_like(local)
    tv_local = np.zeros_like(local)
    f0, f1, f2 = face == 0, face == 1, face == 2
    tu_local[f0, 1] = 1.0; tv_local[f0, 2] = 1.0
    tu_local[f1, 2] = 1.0; tv_local[f1, 0] = 1.0
    tu_local[f2, 0] = 1.0; tv_local[f2, 1] = 1.0
    tu_local = _normalize(tu_local - np.sum(tu_local * local, axis=-1, keepdims=True) * local)
    tv_local = _normalize(tv_local - np.sum(tv_local * local, axis=-1, keepdims=True) * local)

    if style == 'sunlit':
        # Fine micro-pebble competition leather dimple grain
        gu = gu + np.cos(u * 115.0) * np.sin(v * 115.0) * 0.030
        gv = gv + np.sin(u * 115.0) * np.cos(v * 115.0) * 0.030

    shaded_n = _normalize(_normalize(local - gu[..., None] * tu_local - gv[..., None] * tv_local) @ rot_mat.T)
    groove = np.exp(-np.square(seam_dist / groove_w))
    lip = np.exp(-np.square((seam_dist - bevel_w * 0.55) / (bevel_w * 0.35)))
    return shaded_n, panel_id, groove, lip


def _shade_volleyball(world_n, view_dir, rot_mat, style, contact_pulse):
    shaded_n, panel_id, groove, lip = _volleyball_panels_and_normals(world_n, rot_mat, style)
    ndotv = np.clip(np.sum(shaded_n * view_dir, axis=-1), 0.001, 1.0)
    geo_ndotv = np.clip(np.sum(world_n * view_dir, axis=-1), 0.001, 1.0)
    refl = _normalize(2.0 * ndotv[..., None] * shaded_n - view_dir)

    if style == 'sunlit':
        c0, c1, c2 = _srgb_to_linear((234, 162, 32)), _srgb_to_linear((36, 104, 178)), _srgb_to_linear((236, 228, 212))
        albedo = np.where(panel_id[..., None] == 0, c0, np.where(panel_id[..., None] == 1, c1, c2))
        roughness = np.full(panel_id.shape, 0.38, np.float32)
        key_dir = _normalize(np.array([-0.68, 0.54, 0.48], dtype=np.float32))
        key_col = np.array([1.74, 1.50, 1.12], dtype=np.float32)
        rim_dir = _normalize(np.array([0.70, 0.40, -0.58], dtype=np.float32))
        rim_col = np.array([0.58, 0.84, 1.18], dtype=np.float32)
        floor_bounce = np.clip(-shaded_n[..., 1], 0.0, 1.0)[..., None] * albedo * np.array([0.36, 0.22, 0.08], dtype=np.float32)
    else:  # kinetic — tactile vinyl subsurface wrap + clearcoat sheen!
        c0, c1, c2 = _srgb_to_linear((244, 98, 76)), _srgb_to_linear((64, 196, 168)), _srgb_to_linear((246, 234, 216))
        albedo = np.where(panel_id[..., None] == 0, c0, np.where(panel_id[..., None] == 1, c1, c2))
        roughness = np.full(panel_id.shape, 0.30, np.float32)
        key_dir = _normalize(np.array([-0.54, 0.62, 0.56], dtype=np.float32))
        key_col = np.array([1.56, 1.50, 1.42], dtype=np.float32)
        rim_dir = _normalize(np.array([0.64, 0.46, -0.60], dtype=np.float32))
        rim_col = np.array([0.88, 1.14, 1.06], dtype=np.float32)
        floor_bounce = np.clip(-shaded_n[..., 1], 0.0, 1.0)[..., None] * albedo * np.array([0.32, 0.20, 0.16], dtype=np.float32)

    half_vec = _normalize(key_dir + view_dir)
    ndotl = np.clip(np.sum(shaded_n * key_dir, axis=-1), 0.0, 1.0)
    ndoth = np.clip(np.sum(shaded_n * half_vec, axis=-1), 0.0, 1.0)
    vdoth = np.clip(np.sum(view_dir * half_vec, axis=-1), 0.0, 1.0)
    alpha = np.maximum(roughness * roughness, 0.02)
    a2 = alpha * alpha
    denom = ndoth * ndoth * (a2 - 1.0) + 1.0
    ggx_d = a2 / np.maximum(math.pi * denom * denom, 1e-5)
    f0 = np.full_like(albedo, 0.04)
    fresnel_h = f0 + (1.0 - f0) * np.power(1.0 - vdoth, 5.0)[..., None]
    fresnel_v = f0 + (1.0 - f0) * np.power(1.0 - ndotv, 5.0)[..., None]
    wrap = 0.26 if style == 'kinetic' else 0.15
    diff_term = np.clip((np.sum(shaded_n * key_dir, axis=-1) + wrap) / (1.0 + wrap), 0.0, 1.0)
    k_d = 1.0 - fresnel_h
    rim_ndl = np.clip(np.sum(shaded_n * rim_dir, axis=-1), 0.0, 1.0)
    rim_fres = np.power(1.0 - geo_ndotv, 2.6)
    spec = np.minimum((ggx_d[..., None] * fresnel_h) / np.maximum(4.0 * ndotv[..., None] * np.maximum(ndotl[..., None], 0.12), 0.08), 5.0)
    # Crisp toy clearcoat / leather sheen secondary lobe
    clearcoat = np.power(ndoth, 96.0)[..., None] * (0.28 if style == 'kinetic' else 0.14) * key_col
    env = _studio_hdri(refl, style)
    env_weight = (1.0 - roughness * 0.68)[..., None]
    ambient = albedo * (0.16 + 0.12 * (0.5 + 0.5 * shaded_n[..., 1:2]))
    limb_sculpt = (0.80 + 0.20 * np.power(geo_ndotv, 0.55))[..., None]

    color = (
        ambient
        + floor_bounce
        + (k_d * albedo * diff_term[..., None] * limb_sculpt + spec * ndotl[..., None] * 0.65) * key_col
        + clearcoat
        + env * fresnel_v * env_weight * 0.46
        + (rim_fres * (0.35 + 0.65 * rim_ndl))[..., None] * rim_col * (0.82 + 0.42 * contact_pulse)
    )
    color *= (1.0 - (0.54 if style == 'sunlit' else 0.44) * groove[..., None])
    color += (lip * 0.09 * ndotl)[..., None] * key_col
    return color


def _render_3d_ring(ro, rd, depth_buf, center, normal, radius, thickness, color, glow_color,
                    t_sec, *, speed=1.0, solid=False, arc_span=None, opacity=1.0):
    if opacity <= 0.01:
        return None
    n, u_axis, v_axis = _ring_basis(normal)
    denom = _dot3_vec(rd, n)
    valid = np.abs(denom) > 0.02
    oc = center - ro
    num = float(np.dot(oc, n))
    t = np.where(valid, num / np.where(valid, denom, 1.0), -1.0)
    vis = valid & (t > 0.2) & (t < depth_buf)
    if not np.any(vis):
        return None

    ys, xs = np.where(vis)
    p = ro[None, :] + t[ys, xs, None] * rd[ys, xs] - center[None, :]
    pu = p[:, 0] * u_axis[0] + p[:, 1] * u_axis[1] + p[:, 2] * u_axis[2]
    pv = p[:, 0] * v_axis[0] + p[:, 1] * v_axis[1] + p[:, 2] * v_axis[2]
    r = np.sqrt(pu * pu + pv * pv)
    dr = np.abs(r - radius)
    keep = dr < (thickness * 4.0)
    if not np.any(keep):
        return None

    ys, xs, dr, pu, pv = ys[keep], xs[keep], dr[keep], pu[keep], pv[keep]
    ang = np.arctan2(pv, pu)
    phase = ang - t_sec * speed
    core = np.exp(-np.square(dr / thickness))
    glow = np.exp(-np.square(dr / (thickness * 2.8)))
    if arc_span is not None:
        wrapped = (phase + math.pi) % (2.0 * math.pi) - math.pi
        tail = np.exp(-np.square(np.maximum(np.abs(wrapped) - arc_span, 0.0) / 0.25))
        core = core * tail
        glow = glow * tail

    c_arr = np.asarray(color, dtype=np.float32)
    g_arr = np.asarray(glow_color, dtype=np.float32)
    if solid:
        shade = (0.74 + 0.34 * np.sin(ang + 1.05))[:, None]
        a_out = np.clip(core * 0.94 * opacity, 0.0, 1.0)
        return ys, xs, c_arr[None, :] * shade, a_out
    rgb = (core[:, None] * c_arr[None, :] + glow[:, None] * g_arr[None, :] * 0.38) * opacity
    return ys, xs, rgb, None


def _render_mini_sphere(ro, rd, depth_buf, center, radius, srgb_col, key_dir, key_col, style):
    hit, t_s, aa = _intersect_sphere(ro, rd, center, radius)
    front = hit & (t_s < depth_buf)
    if not np.any(front):
        return None, depth_buf
    p = ro[None, :] + t_s[front, None] * rd[front]
    n = (p - center[None, :]) / radius
    v = -rd[front]
    ndotl = np.clip(np.sum(n * key_dir, axis=-1), 0.0, 1.0)
    ndotv = np.clip(np.sum(n * v, axis=-1), 0.001, 1.0)
    h_vec = _normalize(key_dir + v)
    spec = np.power(np.clip(np.sum(n * h_vec, axis=-1), 0.0, 1.0), 48.0)
    albedo = _srgb_to_linear(srgb_col)
    refl = _normalize(2.0 * ndotv[..., None] * n - v)
    env = _studio_hdri(refl, style)
    fres = 0.04 + 0.96 * np.power(1.0 - ndotv, 5.0)[..., None]
    col = albedo * (0.20 + 0.85 * ndotl[..., None]) * key_col + spec[..., None] * key_col * 0.62 + env * fres * 0.55
    new_depth = np.where(front & (aa > 0.45), t_s, depth_buf)
    return (front, col, aa[front]), new_depth


def _add_ball_motion_trail(hdr, ro, rd, trail_pts, ball_radius, trail_col):
    col = np.asarray(trail_col, dtype=np.float32)
    for pt, weight in trail_pts:
        oc = ro - pt
        b = _dot3_vec(rd, oc)
        c = float(np.dot(oc, oc)) - (ball_radius * 0.88) ** 2
        disc = b * b - c
        mask = (disc > 0.0) & (-b > 0.05)
        if np.any(mask):
            soft = np.clip(np.sqrt(np.maximum(disc[mask], 0.0)) / max(ball_radius, 0.1), 0.0, 1.0)
            hdr[mask] += (soft * soft * weight)[..., None] * col[None, :]
    return hdr


def _add_foreground_atmosphere(hdr, sx, sy, atmo_mask, style, t_sec, t_norm, contact_pos_2d, contact_pulse):
    hsx, hsy, hmask = sx[::2, ::2], sy[::2, ::2], atmo_mask[::2, ::2]
    atmo = np.zeros(hsx.shape + (3,), dtype=np.float32)

    if contact_pulse > 0.02 and contact_pos_2d is not None:
        cx2, cy2 = contact_pos_2d
        d2 = (hsx - cx2) ** 2 + (hsy - cy2) ** 2
        flash_col = (1.48, 1.15, 0.54) if style == 'sunlit' else (1.30, 0.74, 0.58)
        fc = np.array(flash_col, dtype=np.float32)
        atmo += (np.exp(-d2 / 0.026) * contact_pulse * 0.08)[..., None] * fc

        # Radiating contact burst sparks & 4-point sparkles flying outward after frame 45 contact!
        dt = max(0.0, t_norm - 0.485)
        if 0.0 < dt < 0.34:
            fade_s = max(0.0, 1.0 - dt / 0.34) ** 1.45
            spark_palette = (
                ((1.52, 1.18, 0.52), (1.38, 0.96, 0.36)) if style == 'sunlit'
                else ((1.42, 0.62, 0.48), (0.42, 1.26, 1.08), (1.50, 1.22, 0.42), (0.94, 0.80, 1.42))
            )
            for k in range(12):
                ang = k * (2.0 * math.pi / 12.0) + 0.28
                spd = 0.85 + 0.50 * ((k * 7) % 3) / 2.0
                px = cx2 + math.cos(ang) * dt * spd
                py = cy2 + math.sin(ang) * dt * spd - 0.36 * dt * dt
                dx_s, dy_s = hsx - px, hsy - py
                r_sp = 0.013 * (0.6 + 0.4 * fade_s)
                sc = np.array(spark_palette[k % len(spark_palette)], dtype=np.float32)
                if style == 'kinetic' and k % 3 == 0:
                    # Cute crisp 4-point cartoon sparkle star!
                    star = (np.exp(-(dx_s * dx_s / (r_sp * r_sp * 0.35) + dy_s * dy_s / (r_sp * r_sp * 4.2)))
                            + np.exp(-(dx_s * dx_s / (r_sp * r_sp * 4.2) + dy_s * dy_s / (r_sp * r_sp * 0.35))))
                    atmo += (star * fade_s * 0.58)[..., None] * sc
                else:
                    atmo += (np.exp(-(dx_s * dx_s + dy_s * dy_s) / (r_sp * r_sp)) * fade_s * 0.68)[..., None] * sc

    if style == 'sunlit':
        # 3 cathedral gym window mullion god-rays + dual-depth golden dust bokeh!
        shift = t_sec * 0.13
        proj = hsx * 0.78 + hsy * 0.52
        b1 = np.exp(-np.square((proj + 0.46 - shift) / 0.20))
        b2 = np.exp(-np.square((proj + 0.02 - shift) / 0.15))
        b3 = np.exp(-np.square((proj - 0.42 - shift) / 0.17))
        vfade = _smoothstep(-0.88, 0.85, hsy)
        atmo += ((b1 * 0.15 + b2 * 0.12 + b3 * 0.09) * vfade)[..., None] * np.array([0.58, 0.40, 0.15], dtype=np.float32)
        # Far tiny sunlit dust specks + near soft warm bokeh orbs
        rng = np.random.default_rng(2026)
        for px, py, pz in zip(rng.uniform(-1.05, 1.05, 28), rng.uniform(-0.72, 0.82, 28), rng.uniform(0.25, 1.0, 28)):
            cx = float(px) + 0.14 * float(pz) * math.sin(t_sec * 1.15 + float(px) * 5.0)
            cy = ((float(py) + 0.09 * float(pz) * t_sec + 0.78) % 1.56) - 0.78
            r = (0.008 + 0.018 * (1.0 - float(pz))) if float(pz) > 0.45 else 0.032
            gain = 0.20 * float(pz) if float(pz) > 0.45 else 0.065
            twinkle = 0.72 + 0.28 * math.sin(t_sec * 3.8 + float(py) * 9.0)
            atmo += (np.exp(-((hsx - cx) ** 2 + (hsy - cy) ** 2) / (r * r)) * gain * twinkle)[..., None] * np.array([1.28, 1.04, 0.58], dtype=np.float32)

    atmo *= hmask[..., None]
    return hdr + cv2.resize(atmo, (STAGE_W, STAGE_H), interpolation=cv2.INTER_LINEAR)


def _apply_cinema_bloom(hdr, style):
    threshold = 1.24 if style == 'sunlit' else 1.36
    strength = 0.11 if style == 'sunlit' else 0.055
    bright = np.maximum(hdr - threshold, 0.0)
    if float(bright.max()) < 1e-3:
        return hdr
    small = cv2.resize(bright, (STAGE_W // 4, STAGE_H // 4), interpolation=cv2.INTER_AREA)
    blur1 = cv2.GaussianBlur(small, (0, 0), 3.5)
    blur2 = cv2.GaussianBlur(small, (0, 0), 8.5)
    glow = cv2.resize(blur1 * 0.70 + blur2 * 0.30, (STAGE_W, STAGE_H), interpolation=cv2.INTER_LINEAR)
    return hdr + glow * strength


def prepare_backdrop_hdr(style, backdrop_rgb):
    lin = _srgb_to_linear(backdrop_rgb)
    return _inv_light_shoulder(lin).astype(np.float32)


def render_3d_stage(style, index, bg_srgb, *, backdrop_hdr=None, episode=None):
    """Render a 720x580 RGBA native-30fps C2-smooth Pixar 3D diorama frame at index 0..89."""
    if style not in SUITE_3D_NAMES:
        raise ValueError(f'未知 3D 视觉风格：{style}')
    if not 0 <= index < 90:
        raise ValueError('3D 舞台帧索引越界')
    ep = select_3d_episode(style, episode=episode)

    sx, sy, edge_mask, scene_mask, atmo_mask = _base_grid()
    t_norm = index / 89.0
    t_sec = (index - 45) / 30.0
    contact_idx_frame = 45
    contact_t = contact_idx_frame / 89.0
    contact_pulse = math.exp(-((t_norm - contact_t) / 0.078) ** 2)
    after_c = max(0.0, t_norm - contact_t)
    shake_xy = _impact_shake(style, index, contact_idx_frame)

    bg_lin = backdrop_hdr if backdrop_hdr is not None else _inv_light_shoulder(_srgb_to_linear(bg_srgb))

    # 1. Animated 3D arena backdrop with subtle depth parallax (full-bleed before unified cinema camera!)
    full_bleed = np.ones((STAGE_H, STAGE_W), dtype=np.float32)
    hdr, cam_mat = _animate_scene_backdrop(style, ep, t_norm, t_sec, shake_xy, bg_lin, full_bleed, return_mat=True)

    # 2. Exact C2-smooth FK skeletal pose + inverse-ray palm/forearm-locked 3D ball physics!
    cam_pos = (0.0, 0.0, 4.6)
    target = (0.0, 0.0, 0.0)
    ro, rd = _camera_rays(cam_pos, target, fov_tan=0.34, sx=sx, sy=sy)

    cal = EPISODE_PROPORTION_CAL[ep]
    hero_mul = float(cal['hero'])
    travel_mul = float(cal['travel'])
    ball_radius = float(cal['ball_r'])
    prop_ratio = ball_radius / (0.188 if style == 'sunlit' else 0.174)

    rig_state = _evaluate_rig_state(ep, index, shake_xy)
    contact_state = _evaluate_rig_state(ep, contact_idx_frame)
    hand_stage_x, hand_stage_y = contact_state['contact_stage_xy']
    off_x, off_y = HERO_CONTACT_OFFSETS[ep]
    contact_3d = _pixel_to_world_point(
        hand_stage_x + off_x * hero_mul, hand_stage_y + off_y * hero_mul, cam_pos, target, depth=4.6,
    )

    squash_y = 1.0
    extra_spheres = ()
    rim_rgb = EPISODE_RIM_RGB[ep]

    def ball_pos_at(tn):
        return contact_3d + ball_delta_for_episode(ep, tn, contact_t) * travel_mul

    ball_center = ball_pos_at(t_norm)

    if style == 'sunlit':
        is_cool_action = ep in ('sunlit_set', 'sunlit_backset', 'sunlit_pipe', 'sunlit_receive')
        rot_mat = _rot_xyz(0.40 + t_sec * 2.0 + (1.6 * after_c), -0.25 - t_sec * 1.45, -0.20)
        trail_col = (1.12, 1.34, 1.56) if is_cool_action else (1.38, 0.98, 0.34)
        ring_col = _srgb_to_linear((78, 168, 224)) if is_cool_action else _srgb_to_linear((234, 166, 42))
        shock_col = (1.36, 1.54, 1.78) if is_cool_action else (1.68, 1.26, 0.50)
        ring_specs = (
            (ball_center, (0.24, 0.90, 0.34), 0.33 * prop_ratio, 0.0072 * prop_ratio, ring_col, (0.0, 0.0, 0.0), 1.8, True, 2.2, 0.86),
            (ball_center, (-0.35, 0.20, 0.92), (0.24 + 0.90 * min(0.45, after_c)) * prop_ratio, 0.0085 * prop_ratio, shock_col, (1.02, 0.74, 0.26), 1.5, False, None, max(0.0, 1.0 - after_c * 2.8) if after_c > 0 else 0.0),
        )
    else:  # kinetic
        squash_y = 1.0 - 0.19 * math.exp(-((t_norm - contact_t) / 0.050) ** 2) + 0.095 * math.exp(-((t_norm - (contact_t + 0.088)) / 0.068) ** 2)
        rot_mat = _rot_xyz(0.35 + t_sec * 1.65, -0.20 + t_sec * 1.15, 0.22 * math.sin(t_sec * 2.6))
        trail_col = (1.36, 0.64, 0.50)
        ring_specs = (
            (ball_center, (-0.25, 0.90, 0.34), 0.30 * prop_ratio, 0.0085 * prop_ratio, _srgb_to_linear((240, 102, 80)), (0.0, 0.0, 0.0), 2.0, True, 2.3, 0.88),
            (ball_center, (0.15, 0.94, 0.30), (0.24 + 0.78 * min(0.45, after_c)) * prop_ratio, 0.0095 * prop_ratio, _srgb_to_linear((64, 196, 168)), (0.0, 0.0, 0.0), -1.6, True, None, max(0.0, 1.0 - after_c * 2.6) if after_c > 0 else 0.0),
        )
        burst = (0.30 + 0.20 * _smoothstep(0.44, 0.80, t_norm)) * prop_ratio
        orb_phase_shift = {
            'kinetic_dive': 0.00, 'kinetic_spike': 0.95, 'kinetic_set': 0.55, 'kinetic_block': 2.25,
            'kinetic_serve': 1.15, 'kinetic_quick': 1.75, 'kinetic_tip': 0.85, 'kinetic_receive': 0.45,
            'kinetic_pipe': 1.35, 'kinetic_double_block': 2.15, 'kinetic_backset': 0.65, 'kinetic_counter': 0.50,
        }.get(ep, 0.75)
        orbs = []
        orb_y_bias = 0.0 if ep == 'kinetic_dive' else 0.14 * prop_ratio
        for ph_o, r_o, col_o, rad_mul, y_mul in (
            (0.15, 0.052, (64, 196, 168), 1.00, 0.22),
            (1.25, 0.038, (112, 194, 246), 1.18, 0.30),
            (2.25, 0.048, (248, 200, 66), 0.95, 0.20),
            (3.35, 0.045, (244, 98, 76), 1.08, 0.24),
            (4.45, 0.040, (152, 136, 222), 1.16, 0.28),
            (5.45, 0.034, (252, 168, 138), 0.90, 0.18),
        ):
            ang = t_sec * 2.25 + ph_o + orb_phase_shift
            pos = ball_center + np.array([
                burst * rad_mul * math.cos(ang),
                orb_y_bias + y_mul * prop_ratio * math.sin(ang * 1.45),
                0.38 * prop_ratio * rad_mul * math.sin(ang),
            ], dtype=np.float32)
            orbs.append((pos, r_o * prop_ratio, col_o))
        extra_spheres = tuple(orbs)

    # 3. True 3D depth-sorted multi-athlete + volleyball + net occlusion compositing:
    #    Layer 1 (behind_net): far-side ball shadow (if ball crossed net) -> behind_net athletes ->
    #                          far-side trail & far-side 3D volleyball/candy/rings
    #    Layer 2 (net plane):  pixel-exact foreground volleyball net mesh, top tape & poles!
    #    Layer 3 (front_of_net): near-side ball shadow -> front_of_net athletes ->
    #                            near-side trail & near-side 3D volleyball/candy/rings!
    sy_grid, sx_grid = np.mgrid[0:STAGE_H, 0:STAGE_W].astype(np.float32)
    behind_net = []
    front_of_net = []
    ally_uniform, opp_uniform = EPISODE_TEAM_UNIFORMS.get(ep, (None, None))
    hero_rig_id = EPISODE_HERO_RIG.get(ep, ep)
    hero_entry = (float(rig_state['floor_px_y']), True, hero_rig_id, rig_state, 1.0, ally_uniform)
    if ep in _HERO_BEHIND_NET_EPISODES:
        behind_net.append(hero_entry)
    else:
        front_of_net.append(hero_entry)

    for sup in _episode_support_cast(ep):
        st = _evaluate_actor_state(
            sup['rig_id'], sup['splines'], index, sup['floor_px_y'],
            flip_x=sup['flip_x'], shake_xy=shake_xy,
        )
        if st is None:
            continue
        sup_uniform = ally_uniform if sup.get('team') == 'ally' else opp_uniform
        entry = (float(sup['floor_px_y']), False, sup['rig_id'], st, float(sup.get('depth_dim', 1.0)), sup_uniform)
        if sup['layer'] == 'behind_net':
            behind_net.append(entry)
        else:
            front_of_net.append(entry)

    behind_net.sort(key=lambda item: item[0])
    front_of_net.sort(key=lambda item: item[0])

    net_z = ball_net_plane_z(ep)
    ball_behind_net = float(ball_center[2]) < net_z
    trail_pts = [(ball_pos_at(max(0.0, t_norm - step * 0.025)), 0.145 * (1.0 - step * 0.16)) for step in range(1, 6)]
    trail_behind = [(pt, w) for pt, w in trail_pts if float(pt[2]) < net_z]
    trail_front = [(pt, w) for pt, w in trail_pts if float(pt[2]) >= net_z]
    far_floor_y = (
        float(np.mean([e[0] for e in behind_net]))
        if behind_net
        else float(rig_state['floor_px_y']) - 72.0
    )

    def _render_ball_and_fx(hdr_buf):
        """Render spinning 18-panel PBR volleyball + Z-buffered candy spheres + orbital/shockwave rings."""
        depth_buf = np.full((STAGE_H, STAGE_W), np.inf, dtype=np.float32)
        if abs(squash_y - 1.0) > 1e-4:
            sx_s = 1.0 / math.sqrt(max(0.5, squash_y))
            radii = np.array([ball_radius * sx_s, ball_radius * squash_y, ball_radius * sx_s], dtype=np.float32)
            hit, t_ball, ball_aa = _intersect_ellipsoid(ro, rd, ball_center, radii)
            inv_r2 = 1.0 / (radii * radii)
        else:
            hit, t_ball, ball_aa = _intersect_sphere(ro, rd, ball_center, ball_radius)
            inv_r2 = None

        if np.any(hit):
            p_hit = ro[None, :] + t_ball[hit, None] * rd[hit]
            n_hit = _normalize((p_hit - ball_center[None, :]) * inv_r2[None, :]) if inv_r2 is not None else (p_hit - ball_center[None, :]) / ball_radius
            v_hit = -rd[hit]
            ball_col = _shade_volleyball(n_hit, v_hit, rot_mat, style, contact_pulse)
            aa_w = ball_aa[hit, None]
            hdr_buf[hit] = hdr_buf[hit] * (1.0 - aa_w) + ball_col * aa_w
            depth_buf = np.where(hit & (ball_aa > 0.45), t_ball, depth_buf)

        if extra_spheres:
            key_dir = _normalize(np.array([-0.50, 0.66, 0.56], dtype=np.float32))
            key_col = np.array([1.65, 1.56, 1.42], dtype=np.float32)
            for sc, sr, scol in extra_spheres:
                res, depth_buf = _render_mini_sphere(ro, rd, depth_buf, sc, sr, scol, key_dir, key_col, style)
                if res is not None:
                    front_m, col_m, aa_m = res
                    hdr_buf[front_m] = hdr_buf[front_m] * (1.0 - aa_m[:, None]) + col_m * aa_m[:, None]

        for r_center, r_norm, r_rad, r_thick, r_col, r_glow, r_spd, r_solid, r_span, r_op in ring_specs:
            ring_res = _render_3d_ring(ro, rd, depth_buf, r_center, r_norm, r_rad, r_thick, r_col, r_glow,
                                       t_sec, speed=r_spd, solid=r_solid, arc_span=r_span, opacity=r_op)
            if ring_res is not None:
                ys, xs, rgb_n, a_n = ring_res
                if r_solid:
                    hdr_buf[ys, xs] = hdr_buf[ys, xs] * (1.0 - a_n[:, None]) + rgb_n * a_n[:, None]
                else:
                    hdr_buf[ys, xs] += rgb_n
        return hdr_buf

    # --- LAYER 1: FAR COURT (STRICTLY BEHIND THE VOLLEYBALL NET!) ---
    if ball_behind_net:
        _add_ball_floor_shadow_and_reflection(hdr, style, ball_center, cam_pos, target, far_floor_y, sx_grid, sy_grid, prop_ratio=prop_ratio)
    for _, is_hero, r_id, st, d_dim, u_id in behind_net:
        _composite_actor(
            hdr, style, r_id, st, index, contact_pulse, rim_rgb,
            sx_grid, sy_grid, is_hero=is_hero, episode=ep if is_hero else None, depth_dim=d_dim, uniform_id=u_id,
        )
    if trail_behind:
        hdr = _add_ball_motion_trail(hdr, ro, rd, trail_behind, ball_radius, trail_col)
    if ball_behind_net:
        hdr = _render_ball_and_fx(hdr)

    # --- LAYER 2: PIXEL-EXACT FOREGROUND VOLLEYBALL NET MESH, TOP TAPE & POLES ---
    # Automatically occludes BOTH far-court athletes AND any volleyball/trail/rings that crossed behind the net!
    _composite_foreground_net(hdr, style, ep, cam_mat, full_bleed)

    # --- LAYER 3: NEAR COURT (STRICTLY IN FRONT OF THE VOLLEYBALL NET!) ---
    if not ball_behind_net:
        _add_ball_floor_shadow_and_reflection(hdr, style, ball_center, cam_pos, target, float(rig_state['floor_px_y']), sx_grid, sy_grid, prop_ratio=prop_ratio)
    for _, is_hero, r_id, st, d_dim, u_id in front_of_net:
        _composite_actor(
            hdr, style, r_id, st, index, contact_pulse, rim_rgb,
            sx_grid, sy_grid, is_hero=is_hero, episode=ep if is_hero else None, depth_dim=d_dim, uniform_id=u_id,
        )
    if trail_front:
        hdr = _add_ball_motion_trail(hdr, ro, rd, trail_front, ball_radius, trail_col)
    if not ball_behind_net:
        hdr = _render_ball_and_fx(hdr)

    # 8. Foreground sunbeams / dual-depth golden dust bokeh / contact sparks & 4-point stars
    c_pt = ball_pos_at(contact_t)
    c_rel = c_pt - ro
    c_z = max(0.5, float(-c_rel[2]))
    contact_2d = (float(c_rel[0]) / (c_z * 0.34), float(c_rel[1]) / (c_z * 0.34))
    hdr = _add_foreground_atmosphere(hdr, sx, sy, atmo_mask, style, t_sec, t_norm, contact_2d, contact_pulse)

    # 8.5 Unified C2-smooth 5-DOF cinema camera (zoom, pan, crane, dutch roll, pitch keystone + seamless card border)
    hdr = _apply_unified_cinema_camera(hdr, style, ep, t_norm, t_sec, bg_lin, scene_mask)

    # 9. Subtle bright-pass bloom + seamless light-shoulder tone mapping
    hdr = _apply_cinema_bloom(hdr, style)
    mapped = _light_shoulder(hdr)
    srgb = np.clip(_linear_to_srgb(mapped) * 255.0, 0.0, 255.0)
    alpha = np.clip(edge_mask * 255.0, 0.0, 255.0)
    return Image.fromarray(np.dstack((srgb, alpha)).astype(np.uint8), mode='RGBA')
