"""24-episode tactical multi-athlete Pixar 3D volleyball repertoire (12 sunlit + 12 kinetic).

Every episode features:
- A unique 3D architectural volleyball arena / pastel miniature diorama
- A pixel-aligned foreground volleyball net occlusion overlay
- 1 to 5 role-calibrated C2-continuous 30fps FK skeletal Pixar athletes (zero clones):
  every teammate ('ally') stands strictly on the hero's side of the net executing authentic
  teammate actions & timing (early pass/set release, decoy run, late transition approach,
  block coverage), while every opponent ('opponent') stands strictly across the net executing
  authentic opposing actions & timing (early serve/spike release, synchronized or late block,
  fooled decoy jump, backcourt serve-receive/digging).
- Court-grounded volleyball positioning & authentic 3D ball physics
- Pure technical volleyball action naming (zero time-of-day wording)
"""
from functools import lru_cache
import json
import math
import numpy as np
from scipy.interpolate import CubicSpline

from .assets import asset_root

SUITE_3D_NAMES = ('sunlit', 'kinetic')

SUITE_3D_EPISODES = {
    'sunlit': (
        'sunlit_spike',
        'sunlit_block',
        'sunlit_set',
        'sunlit_serve',
        'sunlit_dive',
        'sunlit_quick',
        'sunlit_pipe',
        'sunlit_tip',
        'sunlit_receive',
        'sunlit_slide',
        'sunlit_backset',
        'sunlit_cover',
    ),
    'kinetic': (
        'kinetic_dive',
        'kinetic_spike',
        'kinetic_set',
        'kinetic_block',
        'kinetic_serve',
        'kinetic_quick',
        'kinetic_tip',
        'kinetic_receive',
        'kinetic_pipe',
        'kinetic_double_block',
        'kinetic_backset',
        'kinetic_counter',
    ),
}

# Maps each episode ID -> its hero rig ID in rigs.json
EPISODE_HERO_RIG = {
    'sunlit_spike':         'sunlit_spike',
    'sunlit_block':         'sunlit_block',
    'sunlit_set':           'sunlit_set',
    'sunlit_serve':         'sunlit_serve',
    'sunlit_dive':          'sunlit_dive',
    'sunlit_quick':         'sunlit_quick',
    'sunlit_pipe':          'sunlit_pipe',
    'sunlit_tip':           'sunlit_tip',
    'sunlit_receive':       'sunlit_receive',
    'sunlit_slide':         'sunlit_spike',
    'sunlit_backset':       'sunlit_set',
    'sunlit_cover':         'sunlit_receive',
    'kinetic_dive':         'kinetic_dive',
    'kinetic_spike':        'kinetic_spike',
    'kinetic_set':          'kinetic_set',
    'kinetic_block':        'kinetic_block',
    'kinetic_serve':        'kinetic_serve',
    'kinetic_quick':        'kinetic_quick',
    'kinetic_tip':          'kinetic_tip',
    'kinetic_receive':      'kinetic_receive',
    'kinetic_pipe':         'kinetic_pipe',
    'kinetic_double_block': 'kinetic_block',
    'kinetic_backset':      'kinetic_set',
    'kinetic_counter':      'kinetic_receive',
}

# Explicit tactical role definition for every episode's hero athlete
EPISODE_HERO_ROLE = {
    'sunlit_spike':         '四号位强攻主攻（高点重扣）',
    'sunlit_block':         '中路核心副攻（网口封扣）',
    'sunlit_set':           '前排主二传（凌空跳传）',
    'sunlit_serve':         '底线跳发主攻（大力跳发）',
    'sunlit_dive':          '后排自由人（飞身鱼跃救球）',
    'sunlit_quick':         '三号位副攻（短平快攻）',
    'sunlit_pipe':          '后排进攻手（三米线后三）',
    'sunlit_tip':           '网前巧打主攻（指尖轻吊）',
    'sunlit_receive':       '后排自由人（一传稳健垫球）',
    'sunlit_slide':         '二号位副攻（绕网单脚背飞）',
    'sunlit_backset':       '前排主二传（假动作凌空背传）',
    'sunlit_cover':         '后排自由人（重扣防反起球）',
    'kinetic_dive':         '后排自由人（飞身鱼跃救球）',
    'kinetic_spike':        '四号位强攻主攻（斜线暴扣）',
    'kinetic_set':          '前排主二传（跳传组织）',
    'kinetic_block':        '网前核心拦网手（单人高墙封网）',
    'kinetic_serve':        '底线发球手（大力跳发）',
    'kinetic_quick':        '三号位副攻（中路短平快攻）',
    'kinetic_tip':          '网前巧打主攻（轻吊空当）',
    'kinetic_receive':      '后排自由人（稳接强发一传）',
    'kinetic_pipe':         '后排进攻手（三米线后三暴扣）',
    'kinetic_double_block': '中路拦网核心（双人联手封网）',
    'kinetic_backset':      '前排主二传（背传调动防线）',
    'kinetic_counter':      '后排自由人（极限起球转防反）',
}

EPISODE_HERO_FLIP_X = frozenset(('sunlit_backset', 'kinetic_quick', 'kinetic_tip'))
HERO_BEHIND_NET_EPISODES = frozenset(('sunlit_block', 'kinetic_block', 'kinetic_double_block'))

EPISODE_SCENE_FILES = {
    'sunlit_spike':         'sunlit_scene.png',
    'sunlit_block':         'sunlit_block_scene.png',
    'sunlit_set':           'sunlit_set_scene.png',
    'sunlit_serve':         'sunlit_serve_scene.png',
    'sunlit_dive':          'sunlit_dive_scene.png',
    'sunlit_quick':         'sunlit_quick_scene.png',
    'sunlit_pipe':          'sunlit_pipe_scene.png',
    'sunlit_tip':           'sunlit_tip_scene.png',
    'sunlit_receive':       'sunlit_receive_scene.png',
    'sunlit_slide':         'sunlit_slide_scene.png',
    'sunlit_backset':       'sunlit_backset_scene.png',
    'sunlit_cover':         'sunlit_cover_scene.png',
    'kinetic_dive':         'kinetic_scene.png',
    'kinetic_spike':        'kinetic_spike_scene.png',
    'kinetic_set':          'kinetic_set_scene.png',
    'kinetic_block':        'kinetic_block_scene.png',
    'kinetic_serve':        'kinetic_serve_scene.png',
    'kinetic_quick':        'kinetic_quick_scene.png',
    'kinetic_tip':          'kinetic_tip_scene.png',
    'kinetic_receive':      'kinetic_receive_scene.png',
    'kinetic_pipe':         'kinetic_pipe_scene.png',
    'kinetic_double_block': 'kinetic_double_block_scene.png',
    'kinetic_backset':      'kinetic_backset_scene.png',
    'kinetic_counter':      'kinetic_counter_scene.png',
}

EPISODE_NET_FILES = {ep: f'{ep}_net.png' for eps in SUITE_3D_EPISODES.values() for ep in eps}

ALL_RIG_IDS = {
    'sunlit': (
        'sunlit_spike', 'sunlit_block', 'sunlit_set', 'sunlit_serve',
        'sunlit_ready', 'sunlit_block2', 'sunlit_guard',
        'sunlit_approach', 'sunlit_wait_set', 'sunlit_net_read',
        'sunlit_cover_back', 'sunlit_guard_back', 'sunlit_approach_back',
        'sunlit_dive', 'sunlit_quick', 'sunlit_pipe', 'sunlit_tip', 'sunlit_receive',
    ),
    'kinetic': (
        'kinetic_dive', 'kinetic_spike', 'kinetic_set', 'kinetic_block', 'kinetic_block2',
        'kinetic_ready', 'kinetic_ready_boy',
        'kinetic_approach', 'kinetic_wait_set', 'kinetic_net_read',
        'kinetic_cover_back', 'kinetic_guard_back', 'kinetic_approach_back',
        'kinetic_serve', 'kinetic_quick', 'kinetic_tip', 'kinetic_receive', 'kinetic_pipe',
    ),
}

# Pure technical volleyball titles (zero time-of-day wording)
EPISODE_SHOWCASE_TITLES = {
    'sunlit_spike':         '四号位强攻重扣\n高点斜线一锤定音',
    'sunlit_block':         '网前双人高墙拦网\n并肩起跳封死重扣',
    'sunlit_set':           '前排凌空跳传组织\n指尖精准拉开进攻',
    'sunlit_serve':         '底线大力跳发球\n势大力沉直穿网带',
    'sunlit_dive':          '飞身鱼跃极限救球\n低位舒展稳稳兜起',
    'sunlit_quick':         '三号位短平快攻\n中路爆发闪电钉板',
    'sunlit_pipe':          '后排三米线后三进攻\n纵深起跳立体轰炸',
    'sunlit_tip':           '网前轻吊巧打空当\n指尖挑过拦网防线',
    'sunlit_receive':       '一传稳健垫球到位\n扎实手臂送出好球',
    'sunlit_slide':         '二号位背飞绕网突破\n单脚起跳撕开空当',
    'sunlit_backset':       '二传背传撕裂拦网\n声东击西调动防线',
    'sunlit_cover':         '关键防反倒地起球\n化解重扣顺势反击',
    'kinetic_dive':         '飞身鱼跃救球\n极限低位稳稳兜起',
    'kinetic_spike':        '四号位强攻扣杀\n高点跃起斜线暴扣',
    'kinetic_set':          '前排跳传组织\n灵巧指尖托出弧线',
    'kinetic_block':        '网前高墙拦网\n高高跃起双臂封网',
    'kinetic_serve':        '底线大力跳发球\n腾空挥臂直破防线',
    'kinetic_quick':        '三号位短平快攻\n中路快起闪电下球',
    'kinetic_tip':          '网前轻吊巧打\n指尖轻挑落入空当',
    'kinetic_receive':      '一传稳健垫球\n标准手型稳接强发',
    'kinetic_pipe':         '后排三米线进攻\n后场飞跃凌空暴扣',
    'kinetic_double_block': '网前双人封网\n联手起跳筑起高墙',
    'kinetic_backset':      '二传背传假动作\n巧妙晃开对手拦网',
    'kinetic_counter':      '极限防守反击\n稳健起球快速转攻',
}

HERO_FLOOR_Y = {
    'sunlit_spike':         458.0,
    'sunlit_block':         512.0,
    'sunlit_set':           442.0,
    'sunlit_serve':         506.0,
    'sunlit_dive':          494.0,
    'sunlit_quick':         466.0,
    'sunlit_pipe':          514.0,
    'sunlit_tip':           466.0,
    'sunlit_receive':       504.0,
    'sunlit_slide':         462.0,
    'sunlit_backset':       456.0,
    'sunlit_cover':         502.0,
    'kinetic_dive':         424.0,
    'kinetic_spike':        408.0,
    'kinetic_set':          396.0,
    'kinetic_block':        360.0,
    'kinetic_serve':        416.0,
    'kinetic_quick':        410.0,
    'kinetic_tip':          396.0,
    'kinetic_receive':      408.0,
    'kinetic_pipe':         416.0,
    'kinetic_double_block': 334.0,
    'kinetic_backset':      402.0,
    'kinetic_counter':      412.0,
}

HERO_CONTACT_OFFSETS = {
    'sunlit_spike':         (26.0, -26.0),
    'sunlit_block':         (36.0, -20.0),
    'sunlit_set':           (6.0, -28.0),
    'sunlit_serve':         (26.0, -24.0),
    'sunlit_dive':          (16.0, -28.0),
    'sunlit_quick':         (16.0, -10.0),
    'sunlit_pipe':          (18.0, -12.0),
    'sunlit_tip':           (18.0, -22.0),
    'sunlit_receive':       (16.0, -28.0),
    'sunlit_slide':         (16.0, -10.0),
    'sunlit_backset':       (10.0, -28.0),
    'sunlit_cover':         (16.0, -28.0),
    'kinetic_dive':         (22.0, -32.0),
    'kinetic_spike':        (26.0, -24.0),
    'kinetic_set':          (22.0, -32.0),
    'kinetic_block':        (-8.0, -26.0),
    'kinetic_serve':        (-10.0, -34.0),
    'kinetic_quick':        (12.0, -34.0),
    'kinetic_tip':          (-18.0, -22.0),
    'kinetic_receive':      (18.0, -30.0),
    'kinetic_pipe':         (-10.0, -34.0),
    'kinetic_double_block': (-8.0, -26.0),
    'kinetic_backset':      (-14.0, -30.0),
    'kinetic_counter':      (18.0, -30.0),
}

EPISODE_RIM_RGB = {
    'sunlit_spike':         (1.68, 1.28, 0.56),
    'sunlit_block':         (1.72, 1.18, 0.52),
    'sunlit_set':           (1.42, 1.54, 1.72),
    'sunlit_serve':         (1.78, 1.16, 0.44),
    'sunlit_dive':          (1.64, 1.22, 0.72),
    'sunlit_quick':         (1.38, 1.66, 0.88),
    'sunlit_pipe':          (1.28, 1.52, 1.78),
    'sunlit_tip':           (1.74, 1.44, 0.64),
    'sunlit_receive':       (1.32, 1.64, 1.52),
    'sunlit_slide':         (1.68, 1.32, 0.60),
    'sunlit_backset':       (1.42, 1.56, 1.74),
    'sunlit_cover':         (1.56, 1.48, 0.96),
    'kinetic_dive':         (1.48, 0.74, 0.58),
    'kinetic_spike':        (0.68, 1.32, 1.62),
    'kinetic_set':          (1.46, 1.18, 1.58),
    'kinetic_block':        (0.56, 1.44, 1.26),
    'kinetic_serve':        (0.66, 1.34, 1.66),
    'kinetic_quick':        (0.68, 1.52, 1.16),
    'kinetic_tip':          (1.44, 1.12, 1.62),
    'kinetic_receive':      (0.60, 1.46, 1.40),
    'kinetic_pipe':         (1.56, 0.82, 0.96),
    'kinetic_double_block': (0.58, 1.48, 1.32),
    'kinetic_backset':      (1.52, 1.06, 1.36),
    'kinetic_counter':      (1.46, 1.26, 0.68),
}

# Architectural court-proportion calibration per episode:
# Calibrated directly against each arena's warped net pole height & floor perspective depth so
# athletes and regulation-sized volleyball harmonize authentically with the vast court & 2.43m net.
EPISODE_PROPORTION_CAL = {
    # --- 12 SUNLIT ARCHITECTURAL GYMS (~20% slimmer athletes, ~28% truer regulation ball!) ---
    'sunlit_spike':         {'hero': 0.56, 'near': 0.56, 'far': 0.52, 'ball_r': 0.104, 'travel': 0.88, 'jboost': 1.24},
    'sunlit_block':         {'hero': 0.64, 'near': 0.62, 'far': 0.62, 'ball_r': 0.114, 'travel': 0.92, 'jboost': 1.22},
    'sunlit_set':           {'hero': 0.54, 'near': 0.54, 'far': 0.52, 'ball_r': 0.098, 'travel': 0.86, 'jboost': 1.18},
    'sunlit_serve':         {'hero': 0.62, 'near': 0.58, 'far': 0.54, 'ball_r': 0.106, 'travel': 0.90, 'jboost': 1.16},
    'sunlit_dive':          {'hero': 0.60, 'near': 0.58, 'far': 0.54, 'ball_r': 0.102, 'travel': 0.88, 'jboost': 1.00},
    'sunlit_quick':         {'hero': 0.56, 'near': 0.56, 'far': 0.52, 'ball_r': 0.102, 'travel': 0.88, 'jboost': 1.24},
    'sunlit_pipe':          {'hero': 0.60, 'near': 0.56, 'far': 0.52, 'ball_r': 0.104, 'travel': 0.88, 'jboost': 1.20},
    'sunlit_tip':           {'hero': 0.62, 'near': 0.60, 'far': 0.58, 'ball_r': 0.106, 'travel': 0.90, 'jboost': 1.48},
    'sunlit_receive':       {'hero': 0.58, 'near': 0.56, 'far': 0.54, 'ball_r': 0.102, 'travel': 0.88, 'jboost': 1.00},
    'sunlit_slide':         {'hero': 0.62, 'near': 0.58, 'far': 0.56, 'ball_r': 0.106, 'travel': 0.90, 'jboost': 1.22},
    'sunlit_backset':       {'hero': 0.56, 'near': 0.56, 'far': 0.54, 'ball_r': 0.100, 'travel': 0.88, 'jboost': 1.18},
    'sunlit_cover':         {'hero': 0.57, 'near': 0.56, 'far': 0.54, 'ball_r': 0.102, 'travel': 0.88, 'jboost': 1.00},
    # --- 12 KINETIC MINIATURE TABLETOP DIORAMAS (~22% sleeker chibis, ~27% truer regulation ball!) ---
    'kinetic_dive':         {'hero': 0.54, 'near': 0.52, 'far': 0.50, 'ball_r': 0.096, 'travel': 0.82, 'jboost': 1.00},
    'kinetic_spike':        {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.092, 'travel': 0.80, 'jboost': 1.24},
    'kinetic_set':          {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.092, 'travel': 0.80, 'jboost': 1.18},
    'kinetic_block':        {'hero': 0.54, 'near': 0.52, 'far': 0.50, 'ball_r': 0.094, 'travel': 0.82, 'jboost': 1.24},
    'kinetic_serve':        {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.090, 'travel': 0.80, 'jboost': 1.18},
    'kinetic_quick':        {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.092, 'travel': 0.80, 'jboost': 1.24},
    'kinetic_tip':          {'hero': 0.54, 'near': 0.52, 'far': 0.50, 'ball_r': 0.092, 'travel': 0.80, 'jboost': 1.52},
    'kinetic_receive':      {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.090, 'travel': 0.80, 'jboost': 1.00},
    'kinetic_pipe':         {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.092, 'travel': 0.80, 'jboost': 1.22},
    'kinetic_double_block': {'hero': 0.54, 'near': 0.52, 'far': 0.50, 'ball_r': 0.094, 'travel': 0.80, 'jboost': 1.24},
    'kinetic_backset':      {'hero': 0.51, 'near': 0.50, 'far': 0.48, 'ball_r': 0.092, 'travel': 0.80, 'jboost': 1.18},
    'kinetic_counter':      {'hero': 0.52, 'near': 0.50, 'far': 0.48, 'ball_r': 0.090, 'travel': 0.80, 'jboost': 1.00},
}


@lru_cache(maxsize=1)
def _rig_foot_offsets():
    meta = json.loads((asset_root() / 'studio3d/rigs.json').read_text(encoding='utf-8'))
    return {
        k: float(v['rest_foot_y'] - v['root_pivot'][1])
        for k, v in meta.items()
        if isinstance(v, dict) and 'rest_foot_y' in v and 'root_pivot' in v
    }


def _rescale_splines_to_floor(rig_id, splines, floor_px_y, scale_mul, *, jump_boost=1.0):
    """Floor-anchored perspective rescaler: keeps grounded shoes locked on floor_px_y & preserves C2 smoothness!"""
    f = float(scale_mul)
    if abs(f - 1.0) < 1e-4:
        return splines
    tk = splines['cy'].x
    sc_orig = splines['scale'](tk)
    cy_orig = splines['cy'](tk)
    foot_off = _rig_foot_offsets().get(rig_id, 175.0)
    fk = 0.90 if rig_id in ('kinetic_dive', 'sunlit_dive') else 0.94
    alt_orig = float(floor_px_y) - (cy_orig + foot_off * sc_orig * fk)
    sc_new = sc_orig * f
    jump_mul = min(1.30, f * float(jump_boost))
    cy_new = float(floor_px_y) - alt_orig * jump_mul - foot_off * sc_new * fk
    out = dict(splines)
    out['scale'] = CubicSpline(tk, sc_new, bc_type='clamped')
    out['cy'] = CubicSpline(tk, cy_new, bc_type='clamped')
    return out


def build_splines(t_keys, curves_raw):
    tk = np.asarray(t_keys, dtype=np.float64)
    return {k: CubicSpline(tk, np.asarray(v, dtype=np.float64), bc_type='clamped') for k, v in curves_raw.items()}


def _sunlit_ready_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 2.0 * b,  4.5 * b,  5.5 * b, -1.5 * b, -4.5 * b, -1.5 * b,  1.5 * b],
        'head':      [-1.5 * b, -3.5 * b, -4.5 * b,  1.0 * b,  3.5 * b,  1.5 * b, -1.0 * b],
        'r_upper':   [ 3.0 * b,  6.5 * b,  7.0 * b, -2.5 * b, -6.5 * b, -2.0 * b,  2.5 * b],
        'r_forearm': [-3.0 * b, -5.5 * b, -6.0 * b,  3.0 * b,  6.0 * b,  2.0 * b, -2.5 * b],
        'l_upper':   [-2.5 * b, -5.5 * b, -6.0 * b,  2.5 * b,  6.0 * b,  2.0 * b, -2.0 * b],
        'l_forearm': [-2.0 * b, -4.5 * b, -5.0 * b,  3.0 * b,  5.5 * b,  2.0 * b, -2.0 * b],
        'far_arm':   [-2.5 * b, -5.0 * b, -5.5 * b,  2.5 * b,  5.5 * b,  2.0 * b, -2.0 * b],
        'r_thigh':   [-3.0 * b, -5.5 * b, -6.5 * b,  1.5 * b,  4.5 * b,  1.5 * b, -2.5 * b],
        'r_shin':    [ 4.5 * b,  7.5 * b,  9.0 * b, -2.5 * b, -6.0 * b, -2.0 * b,  3.5 * b],
        'l_thigh':   [ 3.0 * b,  5.5 * b,  6.5 * b, -1.5 * b, -4.5 * b, -1.5 * b,  2.5 * b],
        'l_shin':    [-4.0 * b, -7.0 * b, -8.5 * b,  2.0 * b,  5.5 * b,  2.0 * b, -3.0 * b],
    }


def _kinetic_ready_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 2.0 * b,  5.0 * b,  5.5 * b, -1.5 * b, -4.5 * b, -1.5 * b,  1.5 * b],
        'head':      [-2.0 * b, -4.0 * b, -4.5 * b,  2.0 * b,  4.5 * b,  1.5 * b, -1.5 * b],
        'near_arm':  [ 3.0 * b,  6.0 * b,  6.5 * b, -2.5 * b, -6.0 * b, -2.0 * b,  2.5 * b],
        'far_arm':   [ 2.5 * b,  5.5 * b,  6.0 * b, -2.5 * b, -5.5 * b, -2.0 * b,  2.0 * b],
        'r_thigh':   [-3.0 * b, -5.5 * b, -6.5 * b,  1.5 * b,  4.5 * b,  1.5 * b, -2.5 * b],
        'r_shin':    [ 4.0 * b,  7.0 * b,  8.5 * b, -2.0 * b, -6.0 * b, -2.0 * b,  3.5 * b],
        'l_thigh':   [ 3.0 * b,  5.5 * b,  6.5 * b, -1.5 * b, -4.5 * b, -1.5 * b,  2.5 * b],
        'l_shin':    [-3.5 * b, -6.5 * b, -8.0 * b,  2.0 * b,  5.5 * b,  2.0 * b, -3.0 * b],
    }


def _sunlit_approach_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    """Kinetic-chain spike-approach stride: penultimate step-in -> deep squat coil & arm backswing
    -> staggered downward arm-whip with forearm drag -> explosive upward uncoil & forward arm-drive."""
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ -9.0 * b,   3.0 * b,  14.5 * b,   8.5 * b,  -3.5 * b, -11.0 * b, -12.5 * b],
        'head':      [  7.0 * b,  -2.5 * b, -11.5 * b,  -7.0 * b,   3.0 * b,   8.5 * b,   9.5 * b],
        'r_upper':   [-24.0 * b,   2.0 * b,  18.0 * b,  -8.0 * b, -34.0 * b, -48.0 * b, -50.0 * b],
        'r_forearm': [-14.0 * b, -12.0 * b,  -8.0 * b,   8.0 * b,  -6.0 * b, -18.0 * b, -22.0 * b],
        'l_upper':   [-18.0 * b,  -2.0 * b,  14.0 * b, -12.0 * b, -30.0 * b, -43.0 * b, -46.0 * b],
        'l_forearm': [-10.0 * b,  -9.0 * b,  -6.0 * b,   6.0 * b,  -4.0 * b, -14.0 * b, -18.0 * b],
        'far_arm':   [-20.0 * b,   0.0 * b,  15.5 * b, -10.0 * b, -32.0 * b, -45.0 * b, -48.0 * b],
        'l_thigh':   [ 12.0 * b,  -4.0 * b, -15.0 * b,  -8.0 * b,   4.0 * b,  12.0 * b,  14.0 * b],
        'l_shin':    [-16.0 * b,   6.0 * b,  21.0 * b,  11.0 * b,  -6.0 * b, -16.0 * b, -18.0 * b],
        'r_thigh':   [-10.0 * b,   3.0 * b,  13.0 * b,   6.0 * b,  -4.0 * b, -10.0 * b, -12.0 * b],
        'r_shin':    [ 14.0 * b,  -5.0 * b, -19.0 * b,  -9.0 * b,   6.0 * b,  14.0 * b,  16.0 * b],
    }


def _sunlit_wait_set_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    """Grounded setter waiting at the net, hands poised at chest/chin level tracking incoming pass/dig."""
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 3.5 * b,  4.5 * b,  4.0 * b,  1.0 * b, -3.0 * b, -4.5 * b, -2.5 * b],
        'head':      [-2.5 * b, -3.5 * b, -3.0 * b, -0.5 * b,  2.5 * b,  3.5 * b,  2.0 * b],
        'r_upper':   [ 2.5 * b,  3.5 * b,  3.0 * b,  0.5 * b, -4.0 * b, -6.0 * b, -3.5 * b],
        'r_forearm': [ 2.0 * b,  3.0 * b,  2.5 * b,  0.0,      -5.0 * b, -7.0 * b, -4.0 * b],
        'l_upper':   [ 2.0 * b,  3.0 * b,  2.5 * b,  0.5 * b, -3.5 * b, -5.5 * b, -3.0 * b],
        'l_forearm': [ 2.0 * b,  2.5 * b,  2.0 * b,  0.0,      -4.5 * b, -6.5 * b, -3.5 * b],
        'r_thigh':   [-4.5 * b, -6.0 * b, -5.0 * b, -1.0 * b,  3.5 * b,  5.0 * b,  3.0 * b],
        'r_shin':    [ 6.0 * b,  8.0 * b,  6.5 * b,  1.5 * b, -4.5 * b, -6.5 * b, -4.0 * b],
        'l_thigh':   [ 4.0 * b,  5.5 * b,  4.5 * b,  1.0 * b, -3.0 * b, -4.5 * b, -2.5 * b],
        'l_shin':    [-5.5 * b, -7.5 * b, -6.0 * b, -1.5 * b,  4.0 * b,  6.0 * b,  3.5 * b],
    }


def _sunlit_net_read_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    """Grounded front-row blocker reading the setter across the net with hands up at shoulder level."""
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 2.5 * b,  4.5 * b,  5.0 * b,  1.0 * b, -3.5 * b, -4.5 * b, -1.5 * b],
        'head':      [-2.0 * b, -3.5 * b, -4.0 * b, -1.0 * b,  2.5 * b,  3.5 * b,  1.0 * b],
        'r_upper':   [ 3.0 * b,  5.0 * b,  5.5 * b,  1.0 * b, -4.5 * b, -5.5 * b, -2.0 * b],
        'r_forearm': [-2.0 * b, -3.5 * b, -4.0 * b, -0.5 * b,  3.5 * b,  4.5 * b,  1.5 * b],
        'l_upper':   [-3.0 * b, -5.0 * b, -5.5 * b, -1.0 * b,  4.5 * b,  5.5 * b,  2.0 * b],
        'l_forearm': [ 2.0 * b,  3.5 * b,  4.0 * b,  0.5 * b, -3.5 * b, -4.5 * b, -1.5 * b],
        'r_thigh':   [-3.5 * b, -6.0 * b, -6.5 * b, -1.5 * b,  4.0 * b,  5.0 * b,  1.5 * b],
        'r_shin':    [ 5.0 * b,  8.0 * b,  8.5 * b,  2.0 * b, -5.5 * b, -6.5 * b, -2.0 * b],
        'l_thigh':   [ 3.5 * b,  6.0 * b,  6.5 * b,  1.5 * b, -4.0 * b, -5.0 * b, -1.5 * b],
        'l_shin':    [-4.5 * b, -7.5 * b, -8.0 * b, -2.0 * b,  5.0 * b,  6.0 * b,  2.0 * b],
    }


def _kinetic_approach_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    """Lively kinetic-chain chibi spike approach: step-in -> deep squat & backswing -> explosive forward arm-drive."""
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ -8.0 * b,   2.5 * b,  13.5 * b,   7.5 * b,  -3.5 * b, -10.5 * b, -11.5 * b],
        'head':      [  6.0 * b,  -2.0 * b, -10.0 * b,  -5.5 * b,   2.5 * b,   7.5 * b,   8.5 * b],
        'near_arm':  [-22.0 * b,   2.0 * b,  18.0 * b,  -9.0 * b, -32.0 * b, -44.0 * b, -46.0 * b],
        'far_arm':   [-18.0 * b,  -2.0 * b,  14.5 * b, -13.0 * b, -28.0 * b, -40.0 * b, -42.0 * b],
        'l_thigh':   [ 11.0 * b,  -3.5 * b, -14.0 * b,  -7.5 * b,   3.5 * b,  11.0 * b,  13.0 * b],
        'l_shin':    [-15.0 * b,   5.0 * b,  19.5 * b,  10.5 * b,  -5.0 * b, -14.5 * b, -16.5 * b],
        'r_thigh':   [ -9.5 * b,   3.0 * b,  12.0 * b,   5.5 * b,  -3.5 * b,  -9.5 * b, -11.0 * b],
        'r_shin':    [ 13.0 * b,  -4.5 * b, -17.0 * b,  -8.0 * b,   5.0 * b,  13.0 * b,  14.5 * b],
    }


def _kinetic_wait_set_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    """Grounded chibi setter waiting at the net with hands poised at chest level."""
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 3.0 * b,  4.5 * b,  4.0 * b,  1.0 * b, -3.0 * b, -4.5 * b, -2.5 * b],
        'head':      [-2.5 * b, -3.5 * b, -3.0 * b, -0.5 * b,  2.5 * b,  3.5 * b,  2.0 * b],
        'near_arm':  [ 3.0 * b,  4.0 * b,  3.5 * b,  0.5 * b, -5.0 * b, -7.0 * b, -4.0 * b],
        'far_arm':   [ 2.5 * b,  3.5 * b,  3.0 * b,  0.5 * b, -4.5 * b, -6.5 * b, -3.5 * b],
        'r_thigh':   [-4.0 * b, -5.5 * b, -4.5 * b, -1.0 * b,  3.5 * b,  5.0 * b,  2.5 * b],
        'r_shin':    [ 5.5 * b,  7.5 * b,  6.0 * b,  1.5 * b, -4.5 * b, -6.5 * b, -3.5 * b],
        'l_thigh':   [ 3.5 * b,  5.0 * b,  4.0 * b,  1.0 * b, -3.0 * b, -4.5 * b, -2.0 * b],
        'l_shin':    [-5.0 * b, -7.0 * b, -5.5 * b, -1.5 * b,  4.0 * b,  6.0 * b,  3.0 * b],
    }


def _kinetic_net_read_bones(cx_seq, cy_seq, sc_seq, *, b=1.0):
    """Grounded chibi front-row blocker reading across the net with hands poised at cheeks/shoulders."""
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 2.5 * b,  4.5 * b,  5.0 * b,  1.0 * b, -3.5 * b, -4.5 * b, -1.5 * b],
        'head':      [-2.0 * b, -3.5 * b, -4.0 * b, -1.0 * b,  2.5 * b,  3.5 * b,  1.0 * b],
        'r_arm':     [ 3.5 * b,  6.0 * b,  6.5 * b,  1.0 * b, -5.0 * b, -6.5 * b, -2.5 * b],
        'l_arm':     [-3.5 * b, -6.0 * b, -6.5 * b, -1.0 * b,  5.0 * b,  6.5 * b,  2.5 * b],
        'r_thigh':   [-3.5 * b, -5.5 * b, -6.0 * b, -1.5 * b,  4.0 * b,  5.0 * b,  1.5 * b],
        'r_shin':    [ 4.5 * b,  7.5 * b,  8.0 * b,  2.0 * b, -5.0 * b, -6.5 * b, -2.0 * b],
        'l_thigh':   [ 3.5 * b,  5.5 * b,  6.0 * b,  1.5 * b, -4.0 * b, -5.0 * b, -1.5 * b],
        'l_shin':    [-4.5 * b, -7.0 * b, -7.5 * b, -2.0 * b,  5.0 * b,  6.0 * b,  2.0 * b],
    }


def _sunlit_block_bones(cx_seq, cy_seq, sc_seq, *, with_tail=False, amp=1.0, phase='sync'):
    if phase == 'late':
        # Chasing blocker: stays crouched tracking the setter, leaps LATE (t4..t5)!
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-5.0 * amp, -6.0 * amp, -5.5 * amp, -1.5 * amp,  5.0 * amp,  6.5 * amp,  2.5 * amp],
            'head':      [ 4.0 * amp,  4.5 * amp,  4.0 * amp,  1.0 * amp, -3.5 * amp, -4.5 * amp, -1.5 * amp],
            'r_upper':   [-14.0 * amp, -15.0 * amp, -12.0 * amp, -2.0 * amp,  12.0 * amp,  14.0 * amp,  4.0 * amp],
            'r_forearm': [-10.0 * amp, -10.0 * amp,  -8.0 * amp, -2.0 * amp,   6.0 * amp,   7.0 * amp,  2.0 * amp],
            'l_upper':   [ 14.0 * amp,  15.0 * amp,  12.0 * amp,  2.0 * amp, -12.0 * amp, -14.0 * amp, -4.0 * amp],
            'l_forearm': [ 10.0 * amp,  10.0 * amp,   8.0 * amp,  2.0 * amp,  -6.0 * amp,  -7.0 * amp, -2.0 * amp],
            'r_thigh':   [-10.0 * amp, -12.0 * amp, -12.0 * amp, -3.0 * amp,   8.0 * amp,   9.0 * amp, -2.0 * amp],
            'r_shin':    [ 18.0 * amp,  22.0 * amp,  20.0 * amp,  6.0 * amp, -12.0 * amp, -14.0 * amp,  4.0 * amp],
            'l_thigh':   [ -8.0 * amp, -10.0 * amp, -10.0 * amp, -2.0 * amp,   9.0 * amp,  10.0 * amp, -2.0 * amp],
            'l_shin':    [ 16.0 * amp,  19.0 * amp,  18.0 * amp,  5.0 * amp, -11.0 * amp, -12.0 * amp,  4.0 * amp],
        }
    elif phase == 'decoy':
        # Fooled blocker: bites EARLY on the decoy (t2..t3) and drops back down as backset flies away!
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-4.0 * amp,  0.0,  6.0 * amp,  5.0 * amp,  1.0 * amp, -3.0 * amp, -4.0 * amp],
            'head':      [ 3.0 * amp,  0.0, -4.0 * amp, -3.0 * amp,  0.0,        2.5 * amp,  3.0 * amp],
            'r_upper':   [-10.0 * amp,  2.0 * amp, 15.0 * amp, 11.0 * amp, -2.0 * amp, -10.0 * amp, -12.0 * amp],
            'r_forearm': [ -7.0 * amp,  1.0 * amp,  8.0 * amp,  6.0 * amp, -2.0 * amp,  -7.0 * amp,  -8.0 * amp],
            'l_upper':   [ 10.0 * amp, -2.0 * amp, -15.0 * amp, -11.0 * amp,  2.0 * amp, 10.0 * amp,  12.0 * amp],
            'l_forearm': [  7.0 * amp, -1.0 * amp,  -8.0 * amp,  -6.0 * amp,  2.0 * amp,  7.0 * amp,   8.0 * amp],
            'r_thigh':   [-10.0 * amp, -2.0 * amp,  9.0 * amp,  7.0 * amp, -4.0 * amp, -10.0 * amp, -11.0 * amp],
            'r_shin':    [ 18.0 * amp,  4.0 * amp, -14.0 * amp, -10.0 * amp,  8.0 * amp,  18.0 * amp,  20.0 * amp],
            'l_thigh':   [ -8.0 * amp, -1.0 * amp,  10.0 * amp,  8.0 * amp, -3.0 * amp,  -9.0 * amp, -10.0 * amp],
            'l_shin':    [ 16.0 * amp,  3.0 * amp, -12.0 * amp,  -9.0 * amp,  7.0 * amp,  16.0 * amp,  18.0 * amp],
        }
    else:  # sync_contest
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-6.0 * amp, -5.0 * amp, -2.0 * amp,  6.0 * amp,  7.0 * amp,  3.0 * amp,  1.0 * amp],
            'head':      [ 4.0 * amp,  4.0 * amp,  2.0 * amp, -4.0 * amp, -4.0 * amp, -2.0 * amp,  0.0],
            'r_upper':   [-13.0 * amp, -13.0 * amp, -2.0 * amp,  14.0 * amp,  11.0 * amp,  1.0 * amp, -7.0 * amp],
            'r_forearm': [ -9.0 * amp,  -9.0 * amp, -2.0 * amp,   7.0 * amp,   5.0 * amp, -2.0 * amp, -7.0 * amp],
            'l_upper':   [ 13.0 * amp,  13.0 * amp,  2.0 * amp, -14.0 * amp, -11.0 * amp, -1.0 * amp,  7.0 * amp],
            'l_forearm': [  9.0 * amp,   9.0 * amp,  2.0 * amp,  -7.0 * amp,  -5.0 * amp,  2.0 * amp,  7.0 * amp],
            'r_thigh':   [-12.0 * amp, -12.0 * amp, -4.0 * amp,   9.0 * amp,   8.0 * amp, -6.0 * amp, -10.0 * amp],
            'r_shin':    [ 20.0 * amp,  22.0 * amp,  8.0 * amp, -14.0 * amp, -10.0 * amp, 14.0 * amp,  18.0 * amp],
            'l_thigh':   [-10.0 * amp, -10.0 * amp, -2.0 * amp,  10.0 * amp,   8.0 * amp, -5.0 * amp,  -9.0 * amp],
            'l_shin':    [ 18.0 * amp,  20.0 * amp,  6.0 * amp, -12.0 * amp,  -9.0 * amp, 12.0 * amp,  16.0 * amp],
        }
    if with_tail:
        d['tail_base'] = (
            [14.0, 18.0, 22.0, 14.0, -14.0, -20.0, -8.0] if phase == 'late'
            else [10.0, -8.0, -18.0, -12.0, 6.0, 14.0, 10.0] if phase == 'decoy'
            else [16.0, 22.0, 24.0, -10.0, -18.0, -10.0, -4.0]
        )
    return d


def _sunlit_spike_bones(cx_seq, cy_seq, sc_seq, *, phase='sync', with_tail=True):
    if phase == 'early':
        # Opponent server / spiker already struck at F12-F20, now swinging through & landing cleanly!
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [  4.0,   9.0,   7.5,   3.0,  -1.0,  -2.5,  -2.0],
            'head':      [ -3.0,  -6.5,  -5.5,  -2.0,   1.0,   2.0,   1.5],
            'r_upper':   [ 44.0,  56.0,  30.0,   8.0,  -8.0, -14.0, -16.0],
            'r_forearm': [-26.0, -32.0, -14.0,   2.0,   8.0,  10.0,  10.0],
            'l_upper':   [ 38.0,  46.0,  34.0,  20.0,  10.0,   4.0,   2.0],
            'l_forearm': [-16.0, -20.0, -14.0,  -8.0,  -4.0,  -2.0,  -2.0],
            'r_thigh':   [-12.0, -18.0, -16.0,  -6.0,   6.0,  10.0,   9.0],
            'r_shin':    [ 16.0,  26.0,  22.0,   8.0, -10.0, -16.0, -14.0],
            'l_thigh':   [-10.0, -15.0, -13.0,  -5.0,   5.0,   8.0,   7.0],
            'l_shin':    [ 14.0,  22.0,  18.0,   6.0,  -8.0, -13.0, -11.0],
        }
        tb = [-10.0, -24.0, -20.0, -6.0, 10.0, 14.0, 8.0]
        tt = [  2.0, -20.0, -22.0, -8.0, 12.0, 16.0, 10.0]
    elif phase == 'late':
        # Wing / opposite hitter approaching low until setter releases, then exploding UP LATE (t4..t5)!
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-10.0, -11.0,  -9.0,  -4.0,   4.0,   8.0,   5.0],
            'head':      [  8.0,   8.0,   6.0,   2.0,  -4.0,  -6.0,  -3.0],
            'r_upper':   [-20.0, -22.0, -16.0,   8.0,  46.0,  58.0,  32.0],
            'r_forearm': [ -4.0,  -8.0, -16.0, -24.0, -30.0, -24.0,  -8.0],
            'l_upper':   [-14.0, -14.0,  -8.0,  12.0,  44.0,  50.0,  34.0],
            'l_forearm': [ -4.0,  -5.0,  -8.0, -12.0, -20.0, -20.0, -12.0],
            'r_thigh':   [ 10.0,  14.0,  14.0,   4.0, -14.0, -18.0, -14.0],
            'r_shin':    [-14.0, -20.0, -20.0,  -8.0,  18.0,  26.0,  20.0],
            'l_thigh':   [  6.0,  10.0,  10.0,   2.0, -12.0, -16.0, -12.0],
            'l_shin':    [-10.0, -16.0, -16.0,  -6.0,  16.0,  22.0,  16.0],
        }
        tb = [14.0, 18.0, 24.0, 26.0, -8.0, -24.0, -14.0]
        tt = [12.0, 18.0, 26.0, 30.0,  4.0, -22.0, -18.0]
    elif phase == 'decoy':
        # Quick middle/front decoy runner leaping slightly early (t2..t3) to draw opposing blocker!
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-9.0,  -4.0,   5.5,   7.5,   3.0,   0.0,  -2.0],
            'head':      [ 7.0,   3.0,  -4.0,  -5.5,  -2.0,   0.0,   1.5],
            'r_upper':   [-16.0,  8.0,  46.0,  42.0,  14.0,  -6.0, -14.0],
            'r_forearm': [ -8.0, -22.0, -30.0, -22.0,  -4.0,   6.0,   8.0],
            'l_upper':   [-10.0,  10.0,  40.0,  36.0,  18.0,   8.0,   2.0],
            'l_forearm': [ -4.0, -10.0, -18.0, -16.0,  -8.0,  -4.0,  -2.0],
            'r_thigh':   [ 12.0,   6.0, -14.0, -18.0,  -8.0,   4.0,   8.0],
            'r_shin':    [-16.0,  -8.0,  18.0,  24.0,  10.0,  -8.0, -12.0],
            'l_thigh':   [  8.0,   4.0, -12.0, -15.0,  -6.0,   3.0,   6.0],
            'l_shin':    [-12.0,  -6.0,  16.0,  20.0,   8.0,  -6.0, -10.0],
        }
        tb = [16.0, 22.0, -10.0, -22.0, -12.0, 4.0, 10.0]
        tt = [14.0, 24.0,   2.0, -20.0, -14.0, 4.0, 10.0]
    else:  # sync
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-11.0, -11.0,  -5.0,   6.5,   9.5,   5.0,   2.0],
            'head':      [  8.0,   8.0,   3.0,  -5.0,  -6.5,  -3.0,  -1.0],
            'r_upper':   [-20.0, -18.0,  12.0,  52.0,  28.0,   4.0, -10.0],
            'r_forearm': [ -6.0, -14.0, -26.0, -34.0, -12.0,   4.0,   8.0],
            'l_upper':   [-14.0, -12.0,  14.0,  44.0,  38.0,  24.0,  14.0],
            'l_forearm': [ -4.0,  -6.0, -12.0, -20.0, -16.0, -10.0,  -6.0],
            'r_thigh':   [ 12.0,  16.0,   6.0, -15.0, -20.0, -14.0,  -8.0],
            'r_shin':    [-16.0, -22.0, -12.0,  20.0,  28.0,  20.0,  12.0],
            'l_thigh':   [  8.0,  12.0,   4.0, -13.0, -16.0, -12.0,  -6.0],
            'l_shin':    [-12.0, -18.0, -10.0,  18.0,  24.0,  18.0,  10.0],
        }
        tb = [14.0, 20.0, 26.0, -12.0, -24.0, -16.0, -6.0]
        tt = [12.0, 20.0, 28.0,   4.0, -22.0, -18.0, -8.0]
    if with_tail:
        d['tail_base'] = tb
        d['tail_tip'] = tt
    return d


def _sunlit_set_bones(cx_seq, cy_seq, sc_seq, *, backset=False, phase='sync'):
    lean = -1.0 if backset else 1.0
    if phase == 'early':
        # Setter already pushed the set at F10-F18, now descending smoothly & watching the hitter smash!
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [ 5.5,  6.5,  3.5,  0.5, -2.0, -3.0, -2.5],
            'head':      [-4.0, -4.5, -2.5,  0.0,  2.0,  2.5,  2.0],
            'r_upper':   [16.0, 18.0, 10.0,  0.0, -8.0, -11.0, -10.0],
            'r_forearm': [ 9.0, 10.0,  5.0, -2.0, -8.0, -10.0,  -9.0],
            'l_upper':   [-16.0, -18.0, -10.0,  0.0,  8.0,  11.0,  10.0],
            'l_forearm': [ -9.0, -10.0,  -5.0,  2.0,  8.0,  10.0,   9.0],
            'r_thigh':   [  9.0,  10.0,   4.0, -5.0, -10.0, -11.0, -9.0],
            'r_shin':    [-13.0, -14.0,  -6.0,  9.0,  16.0,  18.0, 15.0],
            'l_thigh':   [ 10.0,  11.0,   4.0, -4.0,  -8.0,  -9.0, -7.0],
            'l_shin':    [-14.0, -15.0,  -6.0,  8.0,  14.0,  16.0, 13.0],
        }
    if phase == 'late':
        # Setter tracking libero's dig / first-pass, stepping up & lifting hands LATE (t4..t6) to set!
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-5.5, -6.5, -6.0, -3.5,  2.5,  6.0,  5.0],
            'head':      [ 4.0,  4.5,  4.0,  2.5, -2.0, -4.5, -3.5],
            'r_upper':   [-12.0, -12.0, -10.0, -4.0,  10.0,  17.0,  14.0],
            'r_forearm': [-10.0, -12.0, -10.0, -5.0,   6.0,  10.0,   8.0],
            'l_upper':   [ 12.0,  12.0,  10.0,  4.0, -10.0, -17.0, -14.0],
            'l_forearm': [ 10.0,  12.0,  10.0,  5.0,  -6.0, -10.0,  -8.0],
            'r_thigh':   [-11.0, -13.0, -12.0, -6.0,   6.0,  10.0,   8.0],
            'r_shin':    [ 18.0,  20.0,  19.0, 10.0,  -9.0, -14.0, -11.0],
            'l_thigh':   [ -9.0, -11.0, -10.0, -4.0,   7.0,  11.0,   9.0],
            'l_shin':    [ 15.0,  17.0,  16.0,  8.0, -10.0, -15.0, -12.0],
        }
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [-7.0 * lean, -7.0 * lean, -4.0 * lean,  6.5 * lean,  7.5 * lean,  3.0 * lean,  1.0 * lean],
        'head':      [ 5.0 * lean,  5.0 * lean,  3.0 * lean, -4.5 * lean, -5.0 * lean, -2.0 * lean, -1.0 * lean],
        'r_upper':   [-12.0, -12.0,  -8.0,  18.0,  14.0,   4.0,  -4.0],
        'r_forearm': [-12.0, -14.0, -12.0,  10.0,   8.0,   0.0,  -6.0],
        'l_upper':   [ 12.0,  14.0,  10.0, -18.0, -14.0,  -4.0,   4.0],
        'l_forearm': [ 12.0,  14.0,  12.0, -10.0,  -8.0,   0.0,   6.0],
        'r_thigh':   [-14.0, -16.0,  -6.0,  10.0,  10.0,  -6.0, -12.0],
        'r_shin':    [ 22.0,  24.0,  10.0, -14.0, -12.0,  12.0,  20.0],
        'l_thigh':   [-10.0, -12.0,  -4.0,  12.0,  10.0,  -4.0,  -8.0],
        'l_shin':    [ 18.0,  20.0,   8.0, -16.0, -12.0,  10.0,  16.0],
    }


def _sunlit_receive_bones(cx_seq, cy_seq, sc_seq, *, phase='sync'):
    if phase == 'early_pass':
        # First-passer already sent the pass up to the setter at F12-F18, now settling into low cover!
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-4.0, -5.0, -2.5,  1.5,  4.0,  4.5,  4.0],
            'head':      [ 3.0,  4.0,  2.0, -1.0, -3.0, -3.5, -3.0],
            'tail_base': [-12.0, -14.0, -6.0, 4.0, 10.0, 12.0, 10.0],
            'near_arm':  [-11.0, -13.0, -6.0, 2.0,  7.0,  8.5,  7.5],
            'r_thigh':   [ 5.0,  6.0,  3.0, -2.0, -5.0, -5.5, -5.0],
            'r_shin':    [-7.0, -8.0, -4.0,  3.0,  7.0,  8.0,  7.0],
            'l_thigh':   [-5.0, -6.0, -3.0,  2.0,  5.0,  5.5,  5.0],
            'l_shin':    [ 6.0,  7.0,  3.5, -2.5, -6.0, -7.0, -6.0],
        }
    if phase == 'ready_receive':
        # Opposing serve-receiver crouched tracking the jump serve, bracing forearms LATE (t4..t6)!
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [ 3.0,  5.0,  6.0,  6.5,  4.5, -1.5, -3.5],
            'head':      [-2.0, -3.5, -4.5, -5.0, -3.5,  1.5,  3.0],
            'tail_base': [ 6.0, 10.0, 12.0, 14.0,  8.0, -6.0, -10.0],
            'near_arm':  [ 4.0,  7.0,  9.0, 10.0,  6.0, -6.0, -10.0],
            'r_thigh':   [-4.0, -6.0, -7.5, -8.0, -5.0,  2.0,  4.5],
            'r_shin':    [ 5.5,  8.5, 10.0, 11.0,  7.0, -3.0, -6.0],
            'l_thigh':   [ 4.0,  6.0,  7.5,  8.0,  5.0, -2.0, -4.5],
            'l_shin':    [-5.0, -7.5, -9.0, -9.5, -6.0,  2.5,  5.0],
        }
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ 4.5,  6.0,  6.5,  2.0, -3.0, -5.0, -5.5],
        'head':      [-3.5, -4.5, -5.0, -1.5,  2.5,  4.0,  4.5],
        'tail_base': [10.0, 14.0, 16.0,  4.0, -10.0, -14.0, -15.0],
        'near_arm':  [ 7.0, 10.0, 11.0,  2.0,  -9.0, -13.0, -14.0],
        'r_thigh':   [-5.0, -7.5, -8.0, -2.5,  3.5,  6.0,  6.5],
        'r_shin':    [ 7.0, 10.5, 11.0,  3.5, -5.0, -8.0, -8.5],
        'l_thigh':   [ 5.0,  7.5,  8.0,  2.5, -3.5, -6.0, -6.5],
        'l_shin':    [-6.0, -9.0, -9.5, -3.0,  4.5,  7.0,  7.5],
    }


def _kinetic_chibi_jump_bones(cx_seq, cy_seq, sc_seq, *, swing=1.0, with_tail=False, phase='sync'):
    if phase == 'early':
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [ 4.0 * swing,  7.5 * swing,  6.0 * swing,  2.0 * swing, -1.5 * swing, -2.5 * swing, -2.0 * swing],
            'head':      [-3.0 * swing, -5.5 * swing, -4.5 * swing, -1.5 * swing,  1.5 * swing,  2.0 * swing,  1.5 * swing],
            'r_arm':     [ 8.0 * swing, 24.0 * swing, 16.0 * swing,  4.0 * swing, -6.0 * swing, -10.0 * swing, -10.0 * swing],
            'l_arm':     [14.0 * swing, 20.0 * swing, 14.0 * swing,  6.0 * swing,  0.0,          -4.0 * swing,  -4.0 * swing],
            'r_thigh':   [-10.0, -16.0, -14.0, -5.0,  6.0, 10.0,  8.0],
            'r_shin':    [ 14.0,  22.0,  18.0,  6.0, -9.0, -14.0, -12.0],
            'l_thigh':   [ -8.0, -12.0, -10.0, -4.0,  5.0,  8.0,  6.0],
            'l_shin':    [ 12.0,  18.0,  14.0,  5.0, -7.0, -11.0, -9.0],
        }
    elif phase == 'late':
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-8.0 * swing, -9.0 * swing, -7.0 * swing, -2.5 * swing,  5.5 * swing,  7.5 * swing,  4.0 * swing],
            'head':      [ 6.0 * swing,  6.5 * swing,  5.0 * swing,  2.0 * swing, -4.5 * swing, -5.5 * swing, -3.0 * swing],
            'r_arm':     [-14.0 * swing, -14.0 * swing, -10.0 * swing, -2.0 * swing, 10.0 * swing, 24.0 * swing, 14.0 * swing],
            'l_arm':     [-10.0 * swing, -10.0 * swing,  -6.0 * swing,  4.0 * swing, 18.0 * swing, 20.0 * swing, 12.0 * swing],
            'r_thigh':   [ 10.0,  13.0,  12.0,  3.0, -14.0, -17.0, -11.0],
            'r_shin':    [-14.0, -18.0, -16.0, -5.0,  18.0,  23.0,  15.0],
            'l_thigh':   [  7.0,   9.0,   8.0,  2.0, -11.0, -14.0,  -9.0],
            'l_shin':    [-10.0, -14.0, -12.0, -4.0,  15.0,  19.0,  13.0],
        }
    elif phase == 'decoy':
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-7.0 * swing, -3.0 * swing,  5.0 * swing,  6.5 * swing,  2.5 * swing, -1.0 * swing, -2.0 * swing],
            'head':      [ 5.5 * swing,  2.5 * swing, -4.0 * swing, -5.0 * swing, -2.0 * swing,  1.0 * swing,  1.5 * swing],
            'r_arm':     [-12.0 * swing, -2.0 * swing, 12.0 * swing, 20.0 * swing,  8.0 * swing, -4.0 * swing, -8.0 * swing],
            'l_arm':     [ -8.0 * swing,  4.0 * swing, 18.0 * swing, 16.0 * swing,  8.0 * swing,  0.0,          -2.0 * swing],
            'r_thigh':   [ 10.0,   4.0, -12.0, -16.0,  -7.0,   4.0,   7.0],
            'r_shin':    [-14.0,  -6.0,  16.0,  21.0,   9.0,  -6.0, -10.0],
            'l_thigh':   [  7.0,   3.0, -10.0, -12.0,  -5.0,   3.0,   5.0],
            'l_shin':    [-10.0,  -4.0,  14.0,  17.0,   7.0,  -5.0,  -8.0],
        }
    else:  # sync
        d = {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-9.0 * swing, -9.0 * swing, -3.5 * swing,  6.5 * swing,  8.0 * swing,  4.0 * swing,  1.5 * swing],
            'head':      [ 7.0 * swing,  7.0 * swing,  3.0 * swing, -5.0 * swing, -6.0 * swing, -3.0 * swing, -1.0 * swing],
            'r_arm':     [-14.0 * swing, -12.0 * swing, -4.0 * swing,   6.0 * swing,  26.0 * swing, 14.0 * swing,  2.0 * swing],
            'l_arm':     [-10.0 * swing,  -8.0 * swing,  8.0 * swing,  22.0 * swing,  16.0 * swing,  8.0 * swing,  2.0 * swing],
            'r_thigh':   [ 12.0,  14.0,   6.0, -14.0, -18.0, -12.0,  -6.0],
            'r_shin':    [-16.0, -20.0, -10.0,  20.0,  24.0,  16.0,  10.0],
            'l_thigh':   [  8.0,  10.0,   4.0, -12.0, -14.0, -10.0,  -5.0],
            'l_shin':    [-12.0, -16.0,  -8.0,  18.0,  20.0,  14.0,   8.0],
        }
    if with_tail:
        d['tail_base'] = [12.0, 16.0, 14.0, -12.0, -16.0, -8.0, 2.0]
    return d


def _kinetic_block_bones(cx_seq, cy_seq, sc_seq, *, amp=1.0, phase='sync'):
    if phase == 'late':
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-4.5 * amp, -5.5 * amp, -4.5 * amp, -1.0 * amp,  5.0 * amp,  5.5 * amp,  2.0 * amp],
            'head':      [ 3.5 * amp,  4.0 * amp,  3.5 * amp,  1.0 * amp, -3.5 * amp, -4.0 * amp, -1.5 * amp],
            'r_upper':   [-12.0 * amp, -13.0 * amp, -10.0 * amp, -1.5 * amp,  14.0 * amp,  15.0 * amp,  4.0 * amp],
            'r_forearm': [ -8.0 * amp,  -9.0 * amp,  -7.0 * amp, -1.0 * amp,   7.0 * amp,   8.0 * amp,  2.0 * amp],
            'l_upper':   [ 12.0 * amp,  13.0 * amp,  10.0 * amp,  1.5 * amp, -14.0 * amp, -15.0 * amp, -4.0 * amp],
            'l_forearm': [  8.0 * amp,   9.0 * amp,   7.0 * amp,  1.0 * amp,  -7.0 * amp,  -8.0 * amp, -2.0 * amp],
            'r_thigh':   [-10.0 * amp, -12.0 * amp, -11.0 * amp, -2.5 * amp,   8.0 * amp,   9.0 * amp, -2.0 * amp],
            'r_shin':    [ 16.0 * amp,  19.0 * amp,  18.0 * amp,  5.0 * amp, -12.0 * amp, -13.0 * amp,  4.0 * amp],
            'l_thigh':   [ -8.0 * amp, -10.0 * amp,  -9.0 * amp, -2.0 * amp,   8.0 * amp,   9.0 * amp, -2.0 * amp],
            'l_shin':    [ 14.0 * amp,  17.0 * amp,  16.0 * amp,  4.0 * amp, -11.0 * amp, -12.0 * amp,  3.5 * amp],
        }
    if phase == 'decoy':
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-4.0 * amp,  0.0,  5.5 * amp,  4.5 * amp,  0.5 * amp, -3.0 * amp, -3.5 * amp],
            'head':      [ 3.0 * amp,  0.0, -4.0 * amp, -3.0 * amp,  0.0,        2.5 * amp,  3.0 * amp],
            'r_upper':   [-10.0 * amp,  2.0 * amp, 16.0 * amp, 12.0 * amp, -2.0 * amp, -10.0 * amp, -12.0 * amp],
            'r_forearm': [ -7.0 * amp,  1.0 * amp,  8.0 * amp,  6.0 * amp, -2.0 * amp,  -7.0 * amp,  -8.0 * amp],
            'l_upper':   [ 10.0 * amp, -2.0 * amp, -16.0 * amp, -12.0 * amp,  2.0 * amp, 10.0 * amp,  12.0 * amp],
            'l_forearm': [  7.0 * amp, -1.0 * amp,  -8.0 * amp,  -6.0 * amp,  2.0 * amp,  7.0 * amp,   8.0 * amp],
            'r_thigh':   [-10.0 * amp, -2.0 * amp,  9.0 * amp,  7.0 * amp, -4.0 * amp, -10.0 * amp, -11.0 * amp],
            'r_shin':    [ 16.0 * amp,  4.0 * amp, -13.0 * amp, -10.0 * amp,  8.0 * amp,  16.0 * amp,  18.0 * amp],
            'l_thigh':   [ -8.0 * amp, -1.0 * amp,  9.0 * amp,  7.0 * amp, -3.0 * amp,  -8.0 * amp,  -9.0 * amp],
            'l_shin':    [ 14.0 * amp,  3.0 * amp, -11.0 * amp,  -8.0 * amp,  7.0 * amp,  14.0 * amp,  16.0 * amp],
        }
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [ -5.0 * amp,  -5.0 * amp,  -2.0 * amp,   5.5 * amp,   5.5 * amp,   2.5 * amp,   1.0 * amp],
        'head':      [  4.0 * amp,   4.0 * amp,   2.0 * amp,  -4.0 * amp,  -4.0 * amp,  -2.0 * amp,   0.0],
        'r_upper':   [-14.0 * amp, -14.0 * amp,  -2.0 * amp,  16.0 * amp,  12.0 * amp,   2.0 * amp,  -6.0 * amp],
        'r_forearm': [-10.0 * amp, -10.0 * amp,  -2.0 * amp,   8.0 * amp,   6.0 * amp,  -2.0 * amp,  -6.0 * amp],
        'l_upper':   [ 14.0 * amp,  14.0 * amp,   2.0 * amp, -16.0 * amp, -12.0 * amp,  -2.0 * amp,   6.0 * amp],
        'l_forearm': [ 10.0 * amp,  10.0 * amp,   2.0 * amp,  -8.0 * amp,  -6.0 * amp,   2.0 * amp,   6.0 * amp],
        'r_thigh':   [-12.0 * amp, -12.0 * amp,  -4.0 * amp,   9.0 * amp,   7.0 * amp,  -6.0 * amp, -10.0 * amp],
        'r_shin':    [ 18.0 * amp,  20.0 * amp,   7.0 * amp, -14.0 * amp, -10.0 * amp,  14.0 * amp,  18.0 * amp],
        'l_thigh':   [-10.0 * amp, -10.0 * amp,  -2.0 * amp,  10.0 * amp,   8.0 * amp,  -5.0 * amp,  -8.0 * amp],
        'l_shin':    [ 16.0 * amp,  18.0 * amp,   6.0 * amp, -12.0 * amp,  -9.0 * amp,  12.0 * amp,  16.0 * amp],
    }


def _kinetic_set_bones(cx_seq, cy_seq, sc_seq, *, backset=False, phase='sync'):
    lean = -1.0 if backset else 1.0
    if phase == 'early':
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [ 5.0,  6.0,  3.5,  0.5, -2.0, -3.0, -2.5],
            'head':      [-4.0, -4.5, -2.5,  0.0,  2.0,  2.5,  2.0],
            'bun_left':  [-8.0, -10.0, -4.0,  4.0,  8.0,  9.0,  6.0],
            'bun_right': [-8.0, -10.0, -4.0,  4.0,  8.0,  9.0,  6.0],
            'near_arm':  [-8.0, -10.0, -4.0,  3.0,  8.0, 10.0,  8.0],
            'far_arm':   [-8.0, -10.0, -4.0,  3.0,  7.0,  9.0,  7.0],
            'r_thigh':   [ 9.0,  10.0,  4.0, -5.0, -10.0, -11.0, -9.0],
            'r_shin':    [-13.0, -14.0, -6.0,  9.0,  16.0,  17.0, 14.0],
            'l_thigh':   [ 8.0,   9.0,  4.0, -4.0,  -8.0,  -9.0, -7.0],
            'l_shin':    [-11.0, -12.0, -5.0,  7.0,  13.0,  15.0, 12.0],
        }
    if phase == 'late':
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [-5.5, -6.5, -5.5, -3.0,  2.5,  6.0,  5.0],
            'head':      [ 4.5,  5.0,  4.5,  2.5, -2.0, -4.5, -3.5],
            'bun_left':  [ 7.0,  9.0,  9.0,  4.0, -6.0, -10.0, -7.0],
            'bun_right': [ 7.0,  9.0,  9.0,  4.0, -6.0, -10.0, -7.0],
            'near_arm':  [ 9.0, 11.0, 10.0,  4.0, -7.0, -10.0, -8.0],
            'far_arm':   [ 8.0, 10.0,  9.0,  4.0, -7.0, -10.0, -8.0],
            'r_thigh':   [-10.0, -12.0, -11.0, -5.0,   7.0,  11.0,   8.0],
            'r_shin':    [ 16.0,  19.0,  17.0,  9.0, -10.0, -15.0, -11.0],
            'l_thigh':   [ -8.0, -10.0,  -9.0, -4.0,   6.0,  10.0,   7.0],
            'l_shin':    [ 13.0,  16.0,  14.0,  7.0,  -9.0, -13.0, -10.0],
        }
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [-7.0 * lean, -7.0 * lean, -4.0 * lean,  6.0 * lean,  6.5 * lean,  3.0 * lean,  1.0 * lean],
        'head':      [ 6.0 * lean,  6.0 * lean,  3.0 * lean, -5.0 * lean, -5.0 * lean, -2.0 * lean, -1.0 * lean],
        'bun_left':  [  8.0,  11.0,   8.0, -10.0, -12.0,  -4.0,   4.0],
        'bun_right': [  8.0,  11.0,   8.0, -10.0, -12.0,  -4.0,   4.0],
        'near_arm':  [ 10.0,  12.0,   8.0, -10.0,  -8.0,  -2.0,   2.0],
        'far_arm':   [  8.0,  10.0,   6.0, -10.0,  -8.0,  -2.0,   2.0],
        'r_thigh':   [-12.0, -14.0,  -4.0,  12.0,  10.0,  -6.0, -10.0],
        'r_shin':    [ 20.0,  22.0,   8.0, -16.0, -12.0,  12.0,  18.0],
        'l_thigh':   [-10.0, -12.0,  -4.0,  10.0,   8.0,  -4.0,  -8.0],
        'l_shin':    [ 16.0,  18.0,   6.0, -14.0, -10.0,  10.0,  16.0],
    }


def _kinetic_spike_bones(cx_seq, cy_seq, sc_seq, *, phase='sync'):
    if phase == 'early':
        return {
            'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
            'torso':     [ 4.0,  8.0,  6.5,  2.5, -1.0, -2.5, -2.0],
            'head':      [-3.0, -5.5, -4.5, -1.5,  1.0,  2.0,  1.5],
            'r_upper':   [38.0, 46.0, 24.0,  6.0, -6.0, -12.0, -14.0],
            'r_forearm': [-26.0, -34.0, -14.0, 2.0, 6.0,  8.0,   8.0],
            'l_upper':   [34.0, 42.0, 30.0, 18.0, 8.0,  2.0,   0.0],
            'l_forearm': [-14.0, -18.0, -12.0, -6.0, -3.0, -2.0, -2.0],
            'r_thigh':   [-10.0, -16.0, -14.0, -5.0,  6.0,  9.0,  8.0],
            'r_shin':    [ 14.0,  22.0,  18.0,  6.0, -9.0, -14.0, -12.0],
            'l_thigh':   [ -8.0, -13.0, -11.0, -4.0,  5.0,  7.0,  6.0],
            'l_shin':    [ 12.0,  18.0,  14.0,  5.0, -7.0, -11.0, -9.0],
        }
    return {
        'cx': cx_seq, 'cy': cy_seq, 'scale': sc_seq,
        'torso':     [-10.0, -10.0,  -4.0,   6.5,   8.5,   4.5,   1.5],
        'head':      [  7.0,   7.0,   3.0,  -5.0,  -6.0,  -3.0,  -1.0],
        'r_upper':   [-18.0, -16.0,  10.0,  46.0,  22.0,   4.0,  -8.0],
        'r_forearm': [ -8.0, -14.0, -26.0, -38.0, -14.0,   2.0,   6.0],
        'l_upper':   [-12.0, -10.0,  14.0,  46.0,  38.0,  24.0,  16.0],
        'l_forearm': [ -4.0,  -6.0, -12.0, -18.0, -14.0,  -8.0,  -4.0],
        'r_thigh':   [ 12.0,  14.0,   6.0, -14.0, -18.0, -12.0,  -8.0],
        'r_shin':    [-16.0, -20.0, -10.0,  20.0,  24.0,  18.0,  10.0],
        'l_thigh':   [  8.0,  10.0,   4.0, -12.0, -14.0, -10.0,  -6.0],
        'l_shin':    [-12.0, -16.0,  -8.0,  18.0,  20.0,  14.0,   8.0],
    }


def _raw_hero_motion_splines(episode):
    """Precompute court-grounded C2-continuous clamped cubic splines for all 24 hero athletes."""
    t_mid = 45.0 / 89.0
    t7 = [0.0, 0.16, 0.34, t_mid, 0.68, 0.84, 1.0]
    t7_dive = [0.0, 0.18, 0.36, t_mid, 0.66, 0.84, 1.0]

    # --- 12 SUNLIT HERO EPISODES ---
    if episode == 'sunlit_spike':
        return build_splines(t7, _sunlit_spike_bones(
            [232.0, 252.0, 282.0, 310.0, 334.0, 348.0, 356.0],
            [326.0, 316.0, 286.0, 272.0, 290.0, 316.0, 326.0],
            [0.640, 0.648, 0.658, 0.668, 0.676, 0.682, 0.686],
        ))
    if episode == 'sunlit_block':
        return build_splines(t7, {
            'cx':        [368.0, 362.0, 354.0, 346.0, 340.0, 334.0, 330.0],
            'cy':        [374.0, 360.0, 316.0, 294.0, 320.0, 358.0, 374.0],
            'scale':     [0.720, 0.730, 0.746, 0.758, 0.766, 0.772, 0.776],
            'torso':     [ -7.0,  -6.0,  -2.0,   7.0,   8.0,   4.0,   1.0],
            'head':      [  5.0,   5.0,   2.0,  -5.0,  -5.0,  -2.0,   0.0],
            'r_upper':   [-18.0, -16.0,  -2.0,  24.0,  18.0,   2.0, -10.0],
            'r_forearm': [-14.0, -14.0,  -4.0,  12.0,   8.0,  -4.0, -10.0],
            'l_upper':   [ 18.0,  16.0,   2.0, -24.0, -18.0,  -2.0,  10.0],
            'l_forearm': [ 14.0,  14.0,   4.0, -10.0,  -8.0,   4.0,  10.0],
            'r_thigh':   [-14.0, -14.0,  -4.0,  10.0,   8.0,  -8.0, -14.0],
            'r_shin':    [ 24.0,  24.0,   8.0, -16.0, -12.0,  16.0,  24.0],
            'l_thigh':   [-12.0, -12.0,  -2.0,  12.0,  10.0,  -6.0, -12.0],
            'l_shin':    [ 20.0,  22.0,   6.0, -14.0, -10.0,  14.0,  20.0],
        })
    if episode == 'sunlit_set':
        return build_splines(t7, _sunlit_set_bones(
            [342.0, 352.0, 366.0, 378.0, 390.0, 398.0, 404.0],
            [330.0, 320.0, 294.0, 282.0, 298.0, 320.0, 330.0],
            [0.620, 0.628, 0.638, 0.648, 0.656, 0.662, 0.666],
        ))
    if episode == 'sunlit_serve':
        return build_splines(t7, _sunlit_spike_bones(
            [156.0, 178.0, 206.0, 232.0, 256.0, 274.0, 286.0],
            [394.0, 380.0, 344.0, 326.0, 346.0, 374.0, 386.0],
            [0.620, 0.628, 0.640, 0.650, 0.658, 0.664, 0.668],
            with_tail=False,
        ))
    if episode == 'sunlit_dive':
        return build_splines(t7_dive, {
            'cx':        [208.0, 234.0, 268.0, 298.0, 324.0, 340.0, 348.0],
            'cy':        [414.0, 402.0, 388.0, 386.0, 396.0, 410.0, 414.0],
            'scale':     [0.620, 0.630, 0.644, 0.656, 0.666, 0.674, 0.678],
            'torso':     [-10.0,  -9.0,  -4.0,   5.0,   8.0,   5.0,   2.0],
            'head':      [ 10.0,   9.0,   4.0,  -5.0,  -8.0,  -5.0,  -2.0],
            'tail_base': [ 16.0,  22.0,  18.0, -14.0, -24.0, -14.0,  -4.0],
            'near_arm':  [ 10.0,  12.0,   5.0, -14.0, -11.0,  -4.0,  -1.0],
            'top_thigh': [ 12.0,  14.0,   6.0, -12.0, -16.0, -10.0,  -5.0],
            'top_shin':  [-14.0, -18.0,  -8.0,  16.0,  20.0,  14.0,   8.0],
            'bot_thigh': [ 10.0,  12.0,   5.0, -10.0, -14.0,  -9.0,  -4.0],
            'bot_shin':  [-12.0, -16.0,  -6.0,  14.0,  18.0,  12.0,   6.0],
        })
    if episode == 'sunlit_quick':
        return build_splines(t7, _sunlit_spike_bones(
            [282.0, 298.0, 318.0, 336.0, 350.0, 360.0, 366.0],
            [356.0, 342.0, 302.0, 284.0, 306.0, 340.0, 354.0],
            [0.620, 0.628, 0.640, 0.652, 0.660, 0.666, 0.670],
            with_tail=False,
        ))
    if episode == 'sunlit_pipe':
        return build_splines(t7, _sunlit_spike_bones(
            [216.0, 240.0, 272.0, 302.0, 326.0, 342.0, 352.0],
            [396.0, 382.0, 344.0, 324.0, 346.0, 378.0, 392.0],
            [0.595, 0.605, 0.618, 0.630, 0.640, 0.646, 0.650],
            with_tail=False,
        ))
    if episode == 'sunlit_tip':
        return build_splines(t7, {
            'cx':        [226.0, 240.0, 258.0, 276.0, 290.0, 300.0, 306.0],
            'cy':        [356.0, 338.0, 294.0, 274.0, 296.0, 336.0, 354.0],
            'scale':     [0.615, 0.624, 0.636, 0.648, 0.656, 0.662, 0.666],
            'torso':     [ -8.0,  -8.0,  -3.0,   5.5,   6.5,   3.0,   1.0],
            'head':      [  6.0,   6.0,   2.5,  -4.0,  -4.5,  -2.0,  -0.5],
            'tail_base': [ 12.0,  18.0,  20.0, -12.0, -20.0, -12.0,  -4.0],
            'l_upper':   [-14.0, -12.0,  -2.0,  16.0,  12.0,   2.0,  -6.0],
            'l_forearm': [ -8.0, -10.0,  -4.0,  12.0,   8.0,  -2.0,  -6.0],
            'r_upper':   [  8.0,  10.0,   4.0, -12.0, -14.0,  -8.0,  -2.0],
            'r_forearm': [  6.0,   8.0,   4.0,  -8.0, -10.0,  -6.0,  -2.0],
            'r_thigh':   [-10.0, -12.0,  -4.0,  10.0,   8.0,  -4.0,  -8.0],
            'r_shin':    [ 16.0,  18.0,   6.0, -14.0, -12.0,  10.0,  14.0],
            'l_thigh':   [ -8.0, -10.0,  -3.0,   9.0,   8.0,  -4.0,  -6.0],
            'l_shin':    [ 14.0,  16.0,   5.0, -12.0, -10.0,   8.0,  12.0],
        })
    if episode == 'sunlit_receive':
        return build_splines(t7, _sunlit_receive_bones(
            [236.0, 244.0, 254.0, 264.0, 272.0, 278.0, 282.0],
            [386.0, 392.0, 398.0, 394.0, 382.0, 372.0, 368.0],
            [0.595, 0.602, 0.610, 0.618, 0.624, 0.628, 0.631],
        ))
    if episode == 'sunlit_slide':
        return build_splines(t7, _sunlit_spike_bones(
            [284.0, 310.0, 344.0, 378.0, 408.0, 428.0, 440.0],
            [344.0, 332.0, 298.0, 282.0, 300.0, 330.0, 342.0],
            [0.595, 0.604, 0.616, 0.628, 0.638, 0.644, 0.648],
        ))
    if episode == 'sunlit_backset':
        return build_splines(t7, _sunlit_set_bones(
            [356.0, 362.0, 370.0, 376.0, 382.0, 386.0, 389.0],
            [350.0, 340.0, 314.0, 302.0, 318.0, 340.0, 350.0],
            [0.590, 0.598, 0.608, 0.618, 0.626, 0.632, 0.636],
            backset=True,
        ))
    if episode == 'sunlit_cover':
        return build_splines(t7, _sunlit_receive_bones(
            [224.0, 234.0, 246.0, 258.0, 268.0, 274.0, 278.0],
            [384.0, 390.0, 396.0, 392.0, 380.0, 370.0, 366.0],
            [0.595, 0.602, 0.610, 0.618, 0.624, 0.628, 0.631],
        ))

    # --- 12 KINETIC HERO EPISODES ---
    if episode == 'kinetic_dive':
        return build_splines(t7_dive, {
            'cx':        [146.0, 168.0, 200.0, 228.0, 252.0, 268.0, 276.0],
            'cy':        [382.0, 368.0, 352.0, 348.0, 358.0, 374.0, 380.0],
            'scale':     [0.580, 0.590, 0.604, 0.616, 0.626, 0.634, 0.638],
            'torso':     [-12.0, -10.0,  -5.0,   5.0,   9.0,   6.0,   3.0],
            'head':      [ 12.0,  11.0,   6.0,  -6.0,  -9.0,  -6.0,  -3.0],
            'tail_base': [ 16.0,  24.0,  18.0, -18.0, -28.0, -16.0,  -6.0],
            'tail_tip':  [ 14.0,  22.0,  24.0,   4.0, -26.0, -22.0,  -8.0],
            'near_arm':  [ 12.0,  14.0,   6.0, -20.0, -14.0,  -6.0,  -2.0],
            'top_thigh': [ 12.0,  15.0,   6.0, -14.0, -18.0, -12.0,  -6.0],
            'top_shin':  [-18.0, -22.0, -10.0,  22.0,  26.0,  18.0,  10.0],
            'bot_thigh': [ 16.0,  13.0,   8.0, -10.0, -15.0, -11.0,  -6.0],
            'bot_shin':  [-14.0, -18.0,  -8.0,  18.0,  22.0,  16.0,   8.0],
        })
    if episode == 'kinetic_spike':
        return build_splines(t7, _kinetic_spike_bones(
            [254.0, 270.0, 290.0, 308.0, 322.0, 332.0, 338.0],
            [330.0, 316.0, 286.0, 272.0, 290.0, 316.0, 328.0],
            [0.480, 0.488, 0.500, 0.510, 0.518, 0.524, 0.528],
        ))
    if episode == 'kinetic_set':
        return build_splines(t7, _kinetic_set_bones(
            [314.0, 322.0, 332.0, 340.0, 348.0, 354.0, 358.0],
            [316.0, 306.0, 282.0, 272.0, 284.0, 306.0, 314.0],
            [0.490, 0.498, 0.508, 0.518, 0.526, 0.532, 0.536],
        ))
    if episode == 'kinetic_block':
        return build_splines(t7, _kinetic_block_bones(
            [312.0, 320.0, 332.0, 344.0, 354.0, 362.0, 368.0],
            [274.0, 262.0, 234.0, 222.0, 238.0, 262.0, 272.0],
            [0.500, 0.508, 0.520, 0.530, 0.538, 0.544, 0.548],
        ))
    if episode == 'kinetic_serve':
        return build_splines(t7, _kinetic_chibi_jump_bones(
            [176.0, 194.0, 218.0, 240.0, 260.0, 274.0, 282.0],
            [342.0, 330.0, 298.0, 284.0, 302.0, 328.0, 338.0],
            [0.455, 0.464, 0.476, 0.486, 0.494, 0.500, 0.504],
        ))
    if episode == 'kinetic_quick':
        return build_splines(t7, _kinetic_chibi_jump_bones(
            [442.0, 432.0, 418.0, 406.0, 396.0, 388.0, 384.0],
            [334.0, 322.0, 294.0, 282.0, 298.0, 322.0, 332.0],
            [0.465, 0.474, 0.486, 0.496, 0.504, 0.510, 0.514],
        ))
    if episode == 'kinetic_tip':
        return build_splines(t7, {
            'cx':        [436.0, 424.0, 410.0, 396.0, 384.0, 376.0, 370.0],
            'cy':        [322.0, 304.0, 266.0, 248.0, 268.0, 304.0, 320.0],
            'scale':     [0.460, 0.468, 0.480, 0.490, 0.498, 0.504, 0.508],
            'torso':     [ -7.0,  -7.0,  -3.0,   5.5,   6.0,   3.0,   1.0],
            'head':      [  5.0,   5.0,   2.5,  -4.5,  -4.5,  -2.0,  -0.5],
            'tail_base': [ 12.0,  16.0,  14.0, -12.0, -16.0,  -8.0,   2.0],
            'l_arm':     [-12.0, -10.0,  -2.0,  16.0,  12.0,   2.0,  -6.0],
            'r_arm':     [  8.0,  10.0,   4.0, -12.0, -14.0,  -6.0,  -2.0],
            'r_thigh':   [-10.0, -12.0,  -4.0,  10.0,   8.0,  -4.0,  -8.0],
            'r_shin':    [ 16.0,  18.0,   6.0, -14.0, -10.0,  10.0,  14.0],
            'l_thigh':   [ -8.0, -10.0,  -3.0,   9.0,   7.0,  -4.0,  -6.0],
            'l_shin':    [ 14.0,  16.0,   5.0, -12.0,  -9.0,   8.0,  12.0],
        })
    if episode == 'kinetic_receive':
        return build_splines(t7, _sunlit_receive_bones(
            [244.0, 250.0, 258.0, 266.0, 272.0, 276.0, 279.0],
            [346.0, 352.0, 358.0, 354.0, 342.0, 333.0, 329.0],
            [0.455, 0.462, 0.470, 0.478, 0.484, 0.488, 0.491],
        ))
    if episode == 'kinetic_pipe':
        return build_splines(t7, _kinetic_chibi_jump_bones(
            [212.0, 228.0, 250.0, 272.0, 290.0, 302.0, 310.0],
            [338.0, 326.0, 296.0, 282.0, 298.0, 324.0, 334.0],
            [0.455, 0.464, 0.476, 0.486, 0.494, 0.500, 0.504],
        ))
    if episode == 'kinetic_double_block':
        return build_splines(t7, _kinetic_block_bones(
            [298.0, 306.0, 316.0, 326.0, 334.0, 340.0, 344.0],
            [260.0, 250.0, 226.0, 214.0, 228.0, 250.0, 258.0],
            [0.455, 0.463, 0.475, 0.485, 0.493, 0.499, 0.503],
        ))
    if episode == 'kinetic_backset':
        return build_splines(t7, _kinetic_set_bones(
            [298.0, 306.0, 316.0, 326.0, 334.0, 340.0, 344.0],
            [324.0, 314.0, 290.0, 278.0, 292.0, 314.0, 322.0],
            [0.460, 0.468, 0.478, 0.488, 0.496, 0.502, 0.506],
            backset=True,
        ))
    # kinetic_counter
    return build_splines(t7, _sunlit_receive_bones(
        [244.0, 250.0, 258.0, 266.0, 272.0, 276.0, 279.0],
        [348.0, 354.0, 360.0, 356.0, 344.0, 335.0, 331.0],
        [0.455, 0.462, 0.470, 0.478, 0.484, 0.488, 0.491],
    ))


@lru_cache(maxsize=32)
def hero_motion_splines(episode):
    """Return court-proportion-calibrated C2-continuous clamped cubic splines for all 24 heroes."""
    raw = _raw_hero_motion_splines(episode)
    cal = EPISODE_PROPORTION_CAL[episode]
    rig_id = EPISODE_HERO_RIG[episode]
    return _rescale_splines_to_floor(
        rig_id, raw, HERO_FLOOR_Y[episode], cal['hero'], jump_boost=cal['jboost'],
    )


def _raw_episode_support_cast(episode):
    """Return authentic single-ball-contact tactical casts across all 24 episodes (1-5 athletes per scene).

    Strict Volleyball Tactical Invariant:
    - Every rally has ONE primary ball-contacting athlete (hero; on block episodes, the opposing spiker
      directly across the net hammering INTO the hero's block hands).
    - ZERO non-contact actors ever reuse ball-contact poses (no phantom overhead sets, no mid-air swings
      at empty air, no frozen serve/pass poses while another player touches the ball!).
    - Teammates ('ally', same layer as hero) perform authentic grounded off-ball roles:
      block coverage ('cover_ready'), spike approach takeoff-prep ('approach_prep'), net-waiting setter
      ('wait_receive'), net-ready transition ('net_read'), or synchronized twin block partner ('sync_contest').
    - Opponents ('opponent', strictly across the net) perform authentic opposing roles:
      active net blocking ('sync_contest' / 'late_transition' / 'decoy_fooled'), net-read guard ('net_read'),
      or grounded backcourt defense / serve-receive ('cover_ready').
    """
    t_mid = 45.0 / 89.0
    t7 = [0.0, 0.16, 0.34, t_mid, 0.68, 0.84, 1.0]

    # --- 12 SUNLIT TACTICAL CASTS (3 to 5 players per architectural gym!) ---
    if episode == 'sunlit_spike':
        # 5 PLAYERS (Hero Zone-4 Spiker + 2 Rear-3/4 Block-Cover Teammates facing net vs 2 Twin Opposing Blockers!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方近场保护（背对镜头面向球网低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 478.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [96.0, 100.0, 106.0, 112.0, 118.0, 122.0, 124.0],
                 [384.0, 386.0, 388.0, 382.0, 379.0, 383.0, 385.0],
                 [0.470, 0.475, 0.481, 0.487, 0.492, 0.495, 0.498]))},
            {'rig_id': 'sunlit_guard_back', 'team': 'ally', 'role': '我方右翼后排保护（背对镜头面向球网低姿保护）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 498.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [634.0, 630.0, 624.0, 618.0, 614.0, 612.0, 610.0],
                 [392.0, 394.0, 396.0, 389.0, 386.0, 390.0, 392.0],
                 [0.535, 0.540, 0.546, 0.552, 0.557, 0.561, 0.564]))},
            {'rig_id': 'sunlit_block', 'team': 'opponent', 'role': '对手中路主拦网（正对扣球点同步起跳封斜线）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 396.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [462.0, 456.0, 450.0, 444.0, 440.0, 436.0, 434.0],
                 [304.0, 296.0, 266.0, 248.0, 264.0, 292.0, 304.0],
                 [0.490, 0.497, 0.505, 0.513, 0.517, 0.521, 0.523]))},
            {'rig_id': 'sunlit_block2', 'team': 'opponent', 'role': '对手边路副拦网（并肩同步双人封网）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 392.0, 'depth_dim': 0.92,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [540.0, 534.0, 528.0, 522.0, 518.0, 514.0, 512.0],
                 [302.0, 294.0, 266.0, 250.0, 266.0, 292.0, 302.0],
                 [0.460, 0.467, 0.475, 0.483, 0.487, 0.491, 0.493], with_tail=True, amp=0.85))},
        )
    if episode == 'sunlit_block':
        # 4 PLAYERS (Twin Crimson Blockers + Backcourt Cover Libero behind net facing forward vs Opposing Spiker hitting INTO the block!):
        return (
            {'rig_id': 'sunlit_block2', 'team': 'ally', 'role': '我方双人副拦网（紧贴主拦网并肩合墙封线）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 496.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [524.0, 516.0, 506.0, 496.0, 488.0, 482.0, 478.0],
                 [374.0, 362.0, 322.0, 304.0, 324.0, 358.0, 372.0],
                 [0.640, 0.649, 0.661, 0.671, 0.679, 0.685, 0.689], with_tail=True, amp=0.85))},
            {'rig_id': 'sunlit_ready', 'team': 'ally', 'role': '我方后排自由人（双人拦网后方低姿守区保护）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 494.0, 'depth_dim': 0.89,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [616.0, 612.0, 608.0, 604.0, 600.0, 598.0, 596.0],
                 [392.0, 394.0, 395.0, 388.0, 386.0, 390.0, 392.0],
                 [0.485, 0.490, 0.496, 0.502, 0.507, 0.511, 0.514]))},
            {'rig_id': 'sunlit_spike', 'team': 'opponent', 'role': '对手四号位主攻（正对高墙强攻扣球撞网）', 'phase': 'sync_contest',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 522.0, 'depth_dim': 0.99,
             'splines': build_splines(t7, _sunlit_spike_bones(
                 [146.0, 166.0, 192.0, 214.0, 228.0, 236.0, 240.0],
                 [386.0, 374.0, 342.0, 326.0, 348.0, 376.0, 388.0],
                 [0.640, 0.648, 0.660, 0.670, 0.678, 0.684, 0.688]))},
        )
    if episode == 'sunlit_set':
        # 5 PLAYERS (Hero Jump Setter + Rear-3/4 Cover Passer + Rear-3/4 Approach Wing Hitter vs Front-3/4 Net-Read Blocker + Back Defender!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方后排自由人（背对镜头面向网前低姿跟进保护）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 494.0, 'depth_dim': 0.97,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [148.0, 154.0, 162.0, 170.0, 176.0, 180.0, 182.0],
                 [382.0, 384.0, 386.0, 380.0, 376.0, 380.0, 382.0],
                 [0.545, 0.551, 0.557, 0.563, 0.568, 0.572, 0.575]))},
            {'rig_id': 'sunlit_approach_back', 'team': 'ally', 'role': '我方右翼边攻（背对镜头双臂后摆冲向球网助跑起跳）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 462.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _sunlit_approach_bones(
                 [618.0, 608.0, 602.0, 600.0, 596.0, 588.0, 582.0],
                 [364.0, 370.0, 376.0, 372.0, 361.0, 351.0, 348.0],
                 [0.540, 0.546, 0.553, 0.558, 0.564, 0.570, 0.574]))},
            {'rig_id': 'sunlit_net_read', 'team': 'opponent', 'role': '对手前排副攻（双脚落地网前盯防二传读球）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 392.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _sunlit_net_read_bones(
                 [446.0, 452.0, 458.0, 466.0, 472.0, 476.0, 478.0],
                 [308.0, 310.0, 312.0, 308.0, 304.0, 306.0, 308.0],
                 [0.440, 0.445, 0.451, 0.457, 0.462, 0.466, 0.468]))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手后排防守（网后深区低姿观察传向）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 378.0, 'depth_dim': 0.89,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [282.0, 286.0, 290.0, 294.0, 298.0, 300.0, 302.0],
                 [298.0, 300.0, 301.0, 296.0, 294.0, 297.0, 299.0],
                 [0.405, 0.409, 0.414, 0.419, 0.423, 0.426, 0.428]))},
        )
    if episode == 'sunlit_serve':
        # 4 PLAYERS (Hero Jump Server + Rear-3/4 Ally Guard facing across net vs 2 Front-3/4 Opposing Serve-Receivers!):
        return (
            {'rig_id': 'sunlit_guard_back', 'team': 'ally', 'role': '我方网前队员（背对镜头面向对场准备发球后进拦防）', 'phase': 'net_read',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 432.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [386.0, 390.0, 394.0, 398.0, 402.0, 404.0, 406.0],
                 [342.0, 344.0, 345.0, 341.0, 338.0, 340.0, 342.0],
                 [0.455, 0.460, 0.466, 0.472, 0.477, 0.481, 0.484]))},
            {'rig_id': 'sunlit_ready', 'team': 'opponent', 'role': '对手主一传（后场低姿分腿屈膝准备接发）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 378.0, 'depth_dim': 0.92,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [496.0, 492.0, 486.0, 480.0, 474.0, 470.0, 468.0],
                 [294.0, 296.0, 298.0, 294.0, 290.0, 293.0, 295.0],
                 [0.415, 0.419, 0.424, 0.429, 0.433, 0.436, 0.439]))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手协防一传（边线深区低姿准备接发）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 366.0, 'depth_dim': 0.90,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [612.0, 608.0, 602.0, 596.0, 590.0, 586.0, 584.0],
                 [282.0, 284.0, 286.0, 281.0, 278.0, 281.0, 283.0],
                 [0.390, 0.394, 0.399, 0.404, 0.408, 0.411, 0.414]))},
        )
    if episode == 'sunlit_dive':
        # 4 PLAYERS (Hero Diving Libero + Net-Waiting Setter turned back toward libero vs Opposing Net-Read + Backcourt Guard!):
        return (
            {'rig_id': 'sunlit_wait_set', 'team': 'ally', 'role': '我方网前二传（背靠球网转身面向救球人双手胸前迎候）', 'phase': 'wait_receive',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 438.0, 'depth_dim': 0.97,
             'splines': build_splines(t7, _sunlit_wait_set_bones(
                 [592.0, 584.0, 574.0, 564.0, 556.0, 550.0, 546.0],
                 [334.0, 336.0, 337.0, 333.0, 327.0, 324.0, 326.0],
                 [0.515, 0.520, 0.526, 0.532, 0.538, 0.542, 0.545]))},
            {'rig_id': 'sunlit_net_read', 'team': 'opponent', 'role': '对手前排副攻（球已过网，落地网口盯防反击）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 358.0, 'depth_dim': 0.92,
             'splines': build_splines(t7, _sunlit_net_read_bones(
                 [426.0, 422.0, 416.0, 410.0, 406.0, 404.0, 402.0],
                 [272.0, 274.0, 275.0, 271.0, 268.0, 270.0, 272.0],
                 [0.440, 0.445, 0.451, 0.457, 0.461, 0.465, 0.467]))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手后排防守（低姿做好防反二次防守准备）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 362.0, 'depth_dim': 0.89,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [244.0, 248.0, 252.0, 256.0, 260.0, 262.0, 264.0],
                 [282.0, 284.0, 285.0, 280.0, 278.0, 281.0, 283.0],
                 [0.410, 0.414, 0.419, 0.424, 0.428, 0.431, 0.434]))},
        )
    if episode == 'sunlit_quick':
        # 4 PLAYERS (Low-angle worm's-eye gym: Hero Zone-3 Quick Hitter + Rear-3/4 Cover vs Far Middle Blocker & Guard!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方保护队友（背对镜头面向快攻手低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 462.0, 'depth_dim': 0.97,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [146.0, 152.0, 158.0, 164.0, 168.0, 170.0, 172.0],
                 [358.0, 360.0, 362.0, 356.0, 353.0, 357.0, 359.0],
                 [0.525, 0.530, 0.536, 0.542, 0.547, 0.551, 0.554]))},
            {'rig_id': 'sunlit_block2', 'team': 'opponent', 'role': '对手中路副攻（正对三号位急追起跳封快攻）', 'phase': 'late_transition',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 378.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [468.0, 462.0, 454.0, 444.0, 436.0, 430.0, 426.0],
                 [292.0, 292.0, 284.0, 262.0, 236.0, 234.0, 258.0],
                 [0.465, 0.472, 0.480, 0.488, 0.494, 0.498, 0.501], with_tail=True, amp=0.85, phase='late'))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手后排防守（压低重心防中路钉板）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 374.0, 'depth_dim': 0.90,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [602.0, 598.0, 592.0, 586.0, 582.0, 580.0, 578.0],
                 [288.0, 290.0, 291.0, 285.0, 283.0, 287.0, 289.0],
                 [0.415, 0.420, 0.425, 0.430, 0.434, 0.437, 0.440]))},
        )
    if episode == 'sunlit_pipe':
        # 4 PLAYERS (Hero Back-Row Pipe Attacker + Rear-3/4 Cover Teammate facing net vs Net Blocker + Deep Defender!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方近场保护（背对镜头面向进攻手低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 446.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [102.0, 108.0, 114.0, 120.0, 124.0, 126.0, 128.0],
                 [346.0, 348.0, 350.0, 344.0, 341.0, 345.0, 347.0],
                 [0.505, 0.510, 0.516, 0.522, 0.527, 0.531, 0.534]))},
            {'rig_id': 'sunlit_block', 'team': 'opponent', 'role': '对手中路拦网（同步起跳封堵后三路线）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 356.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [476.0, 470.0, 462.0, 454.0, 448.0, 444.0, 442.0],
                 [268.0, 260.0, 232.0, 218.0, 234.0, 260.0, 270.0],
                 [0.440, 0.446, 0.454, 0.460, 0.465, 0.468, 0.471]))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手后排自由人（网后深区低姿防重扣）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 362.0, 'depth_dim': 0.89,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [598.0, 594.0, 588.0, 582.0, 578.0, 576.0, 574.0],
                 [282.0, 284.0, 285.0, 279.0, 277.0, 281.0, 283.0],
                 [0.395, 0.400, 0.405, 0.410, 0.414, 0.417, 0.420]))},
        )
    if episode == 'sunlit_tip':
        # 4 PLAYERS (Hero Fingertip Dinker + Rear-3/4 Ally Cover facing net vs Fooled Heavy Blocker + Deep Defender!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方跟进保护（背对镜头面向网口低姿保护）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 470.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [134.0, 140.0, 146.0, 152.0, 156.0, 158.0, 160.0],
                 [370.0, 372.0, 374.0, 368.0, 365.0, 369.0, 371.0],
                 [0.490, 0.495, 0.501, 0.507, 0.512, 0.516, 0.519]))},
            {'rig_id': 'sunlit_block', 'team': 'opponent', 'role': '对手网前重拦（全力起跳封重扣却被轻吊挑过）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 406.0, 'depth_dim': 0.95,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [440.0, 434.0, 426.0, 418.0, 412.0, 408.0, 406.0],
                 [314.0, 306.0, 274.0, 258.0, 274.0, 304.0, 314.0],
                 [0.520, 0.527, 0.537, 0.545, 0.551, 0.555, 0.558]))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手后排防守（退守深区防重扣，错失网前轻吊空当）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 386.0, 'depth_dim': 0.90,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [590.0, 586.0, 580.0, 574.0, 570.0, 568.0, 566.0],
                 [302.0, 304.0, 305.0, 299.0, 297.0, 300.0, 302.0],
                 [0.420, 0.424, 0.429, 0.434, 0.438, 0.441, 0.444]))},
        )
    if episode == 'sunlit_receive':
        # 4 PLAYERS (Hero Passer + Net-Waiting Setter facing passer + Rear-3/4 Approach Hitter facing net vs Opposing Net-Read!):
        return (
            {'rig_id': 'sunlit_wait_set', 'team': 'ally', 'role': '我方网前二传（背靠球网面向一传手双手胸前迎候）', 'phase': 'wait_receive',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 432.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_wait_set_bones(
                 [476.0, 472.0, 466.0, 460.0, 456.0, 452.0, 450.0],
                 [334.0, 336.0, 337.0, 333.0, 327.0, 324.0, 326.0],
                 [0.480, 0.485, 0.491, 0.497, 0.502, 0.506, 0.509]))},
            {'rig_id': 'sunlit_approach_back', 'team': 'ally', 'role': '我方右翼边攻（背对镜头面向网前双臂后摆蓄势冲网）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 500.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _sunlit_approach_bones(
                 [612.0, 602.0, 596.0, 594.0, 590.0, 582.0, 576.0],
                 [404.0, 410.0, 416.0, 412.0, 401.0, 391.0, 388.0],
                 [0.525, 0.530, 0.535, 0.540, 0.545, 0.550, 0.553]))},
            {'rig_id': 'sunlit_net_read', 'team': 'opponent', 'role': '对手前排拦网（发球已过网，网口盯防迎战一攻）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 366.0, 'depth_dim': 0.91,
             'splines': build_splines(t7, _sunlit_net_read_bones(
                 [176.0, 180.0, 184.0, 188.0, 192.0, 194.0, 196.0],
                 [286.0, 288.0, 289.0, 285.0, 282.0, 284.0, 286.0],
                 [0.405, 0.410, 0.415, 0.420, 0.424, 0.427, 0.429]))},
        )
    if episode == 'sunlit_slide':
        # 4 PLAYERS (Hero Slide Hitter + Rear-3/4 Cover Teammate facing net vs Late-Chasing Blocker + Deep Defender!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方保护队友（背对镜头面向背飞攻手低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 458.0, 'depth_dim': 0.97,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [144.0, 150.0, 156.0, 162.0, 166.0, 168.0, 170.0],
                 [356.0, 358.0, 360.0, 354.0, 351.0, 355.0, 357.0],
                 [0.525, 0.530, 0.536, 0.542, 0.547, 0.551, 0.554]))},
            {'rig_id': 'sunlit_block2', 'team': 'opponent', 'role': '对手拦网手（向右急追背飞延迟起跳封堵）', 'phase': 'late_transition',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 376.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [488.0, 496.0, 506.0, 516.0, 524.0, 530.0, 534.0],
                 [284.0, 284.0, 278.0, 258.0, 232.0, 230.0, 254.0],
                 [0.475, 0.482, 0.490, 0.498, 0.504, 0.508, 0.511], with_tail=True, amp=0.85, phase='late'))},
            {'rig_id': 'sunlit_guard', 'team': 'opponent', 'role': '对手后排防守（斜线深区低姿卡位防背飞）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 366.0, 'depth_dim': 0.90,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [648.0, 644.0, 640.0, 636.0, 632.0, 630.0, 628.0],
                 [284.0, 286.0, 287.0, 282.0, 280.0, 283.0, 285.0],
                 [0.415, 0.419, 0.424, 0.429, 0.433, 0.436, 0.438]))},
        )
    if episode == 'sunlit_backset':
        # 5 PLAYERS (Hero Back-Setter + Rear-3/4 Left Cover + Rear-3/4 Right Approach Hitter facing net
        # vs Fooled Left Blocker jumping early + Grounded Right Net-Read Blocker!):
        return (
            {'rig_id': 'sunlit_cover_back', 'team': 'ally', 'role': '我方左路保护（背对镜头面向球网低姿保护）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 462.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_ready_bones(
                 [146.0, 152.0, 160.0, 168.0, 174.0, 178.0, 180.0],
                 [362.0, 364.0, 366.0, 360.0, 357.0, 361.0, 363.0],
                 [0.515, 0.520, 0.526, 0.532, 0.537, 0.541, 0.544]))},
            {'rig_id': 'sunlit_approach_back', 'team': 'ally', 'role': '我方右翼接应（背对镜头双臂后摆全力冲向空网迎扣背传）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 464.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _sunlit_approach_bones(
                 [618.0, 608.0, 602.0, 600.0, 596.0, 588.0, 582.0],
                 [368.0, 374.0, 380.0, 376.0, 365.0, 355.0, 352.0],
                 [0.535, 0.541, 0.548, 0.553, 0.559, 0.565, 0.569]))},
            {'rig_id': 'sunlit_block', 'team': 'opponent', 'role': '对手左路拦网（被左路假象晃骗提前起跳扑空）', 'phase': 'decoy_fooled',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 396.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _sunlit_block_bones(
                 [254.0, 250.0, 246.0, 244.0, 244.0, 246.0, 248.0],
                 [306.0, 286.0, 254.0, 256.0, 284.0, 306.0, 310.0],
                 [0.455, 0.461, 0.469, 0.476, 0.481, 0.485, 0.488], phase='decoy', amp=0.9))},
            {'rig_id': 'sunlit_net_read', 'team': 'opponent', 'role': '对手右路拦网（看穿背传后网口紧急横移盯防）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 396.0, 'depth_dim': 0.92,
             'splines': build_splines(t7, _sunlit_net_read_bones(
                 [446.0, 452.0, 458.0, 466.0, 472.0, 476.0, 478.0],
                 [312.0, 314.0, 315.0, 311.0, 307.0, 309.0, 311.0],
                 [0.455, 0.462, 0.470, 0.478, 0.484, 0.488, 0.491]))},
        )
    if episode == 'sunlit_cover':
        # 4 PLAYERS (Hero Digging Libero + Net-Waiting Setter facing libero + Rear-3/4 Approach Hitter facing net vs Opposing Net-Read!):
        return (
            {'rig_id': 'sunlit_wait_set', 'team': 'ally', 'role': '我方网前二传（背靠球网面向自由人迎候防反起球）', 'phase': 'wait_receive',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 438.0, 'depth_dim': 0.96,
             'splines': build_splines(t7, _sunlit_wait_set_bones(
                 [480.0, 476.0, 470.0, 464.0, 458.0, 454.0, 452.0],
                 [340.0, 342.0, 343.0, 339.0, 333.0, 330.0, 332.0],
                 [0.475, 0.480, 0.486, 0.492, 0.497, 0.501, 0.504]))},
            {'rig_id': 'sunlit_approach_back', 'team': 'ally', 'role': '我方反击边攻（背对镜头面向网前双臂后摆助跑转防反）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 500.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _sunlit_approach_bones(
                 [612.0, 602.0, 596.0, 594.0, 590.0, 582.0, 576.0],
                 [404.0, 410.0, 416.0, 412.0, 401.0, 391.0, 388.0],
                 [0.520, 0.525, 0.530, 0.535, 0.540, 0.545, 0.548]))},
            {'rig_id': 'sunlit_net_read', 'team': 'opponent', 'role': '对手网前拦网（进攻被防起，立即落地网口盯防反击）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 276.0, 'depth_dim': 0.90,
             'splines': build_splines(t7, _sunlit_net_read_bones(
                 [306.0, 302.0, 298.0, 294.0, 290.0, 288.0, 286.0],
                 [208.0, 210.0, 211.0, 207.0, 204.0, 206.0, 208.0],
                 [0.345, 0.349, 0.354, 0.359, 0.363, 0.366, 0.368]))},
        )

    # --- 12 KINETIC TACTICAL CASTS (3 to 5 Pop-Vinyl chibis — Rear-3/4 near allies, Front-3/4 far opponents!) ---
    if episode == 'kinetic_dive':
        # 4 PLAYERS (Hero Diving Libero + Net-Waiting Setter facing libero vs Opposing Net-Read + Backcourt Guard!):
        return (
            {'rig_id': 'kinetic_wait_set', 'team': 'ally', 'role': '我方网前二传（背靠球网面向救球人双手胸前迎候）', 'phase': 'wait_receive',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 392.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_wait_set_bones(
                 [430.0, 426.0, 420.0, 414.0, 410.0, 406.0, 404.0],
                 [342.0, 344.0, 345.0, 341.0, 336.0, 334.0, 336.0],
                 [0.375, 0.380, 0.386, 0.392, 0.396, 0.400, 0.402]))},
            {'rig_id': 'kinetic_net_read', 'team': 'opponent', 'role': '对手网前副攻（球已过网，落地网口盯防反击）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 286.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _kinetic_net_read_bones(
                 [336.0, 332.0, 326.0, 320.0, 316.0, 314.0, 312.0],
                 [238.0, 240.0, 241.0, 237.0, 234.0, 236.0, 238.0],
                 [0.365, 0.370, 0.376, 0.382, 0.386, 0.390, 0.392]))},
            {'rig_id': 'kinetic_ready', 'team': 'opponent', 'role': '对手后排保护（网后低姿准备二次防守）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 338.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [544.0, 540.0, 535.0, 530.0, 526.0, 524.0, 522.0],
                 [290.0, 292.0, 293.0, 287.0, 284.0, 288.0, 290.0],
                 [0.365, 0.369, 0.374, 0.379, 0.383, 0.386, 0.389]))},
        )
    if episode == 'kinetic_spike':
        # 5 PLAYERS (Low-angle rim-height clay court: Hero Wing Spiker + Rear-3/4 Cover vs Twin Opposing Blockers + Far Digger!):
        return (
            {'rig_id': 'kinetic_guard_back', 'team': 'ally', 'role': '我方保护队友（背对镜头面向攻手低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 416.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [176.0, 180.0, 184.0, 188.0, 192.0, 194.0, 196.0],
                 [366.0, 368.0, 369.0, 364.0, 361.0, 364.0, 366.0],
                 [0.375, 0.380, 0.385, 0.390, 0.394, 0.397, 0.400]))},
            {'rig_id': 'kinetic_block', 'team': 'opponent', 'role': '对手中路拦网（同步起跳封斜线）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 316.0, 'depth_dim': 0.95,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [406.0, 402.0, 396.0, 390.0, 386.0, 382.0, 380.0],
                 [248.0, 240.0, 218.0, 206.0, 220.0, 240.0, 248.0],
                 [0.395, 0.400, 0.408, 0.415, 0.420, 0.424, 0.427]))},
            {'rig_id': 'kinetic_block2', 'team': 'opponent', 'role': '对手双人副拦网（并肩沿网合墙）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 338.0, 'depth_dim': 0.95,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [470.0, 466.0, 460.0, 454.0, 450.0, 447.0, 445.0],
                 [272.0, 264.0, 242.0, 230.0, 244.0, 264.0, 272.0],
                 [0.390, 0.395, 0.403, 0.410, 0.415, 0.419, 0.422], amp=0.65))},
            {'rig_id': 'kinetic_ready', 'team': 'opponent', 'role': '对手后排自由人（双人拦网后方低姿守区）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 308.0, 'depth_dim': 0.91,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [548.0, 544.0, 540.0, 536.0, 532.0, 530.0, 528.0],
                 [260.0, 262.0, 263.0, 258.0, 255.0, 258.0, 260.0],
                 [0.350, 0.354, 0.359, 0.363, 0.367, 0.370, 0.373]))},
        )
    if episode == 'kinetic_set':
        # 4 PLAYERS (Hero Jump Setter + Rear-3/4 Cover Teammate + Rear-3/4 Approach Wing Hitter facing net vs Net-Read Blocker!):
        return (
            {'rig_id': 'kinetic_cover_back', 'team': 'ally', 'role': '我方一传保护（背对镜头面向网前低姿跟进保护）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 388.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [236.0, 240.0, 244.0, 248.0, 252.0, 254.0, 256.0],
                 [338.0, 340.0, 341.0, 336.0, 333.0, 336.0, 338.0],
                 [0.380, 0.385, 0.390, 0.395, 0.399, 0.402, 0.405]))},
            {'rig_id': 'kinetic_approach_back', 'team': 'ally', 'role': '我方右翼边攻（背对镜头双臂后摆冲向球网助跑迎扣）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 402.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_approach_bones(
                 [482.0, 474.0, 469.0, 467.0, 464.0, 458.0, 454.0],
                 [350.0, 355.0, 360.0, 356.0, 347.0, 339.0, 336.0],
                 [0.375, 0.380, 0.385, 0.390, 0.395, 0.399, 0.402]))},
            {'rig_id': 'kinetic_net_read', 'team': 'opponent', 'role': '对手网前拦网（落地双手胸前盯防二传读球）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 308.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_net_read_bones(
                 [484.0, 480.0, 476.0, 472.0, 468.0, 464.0, 462.0],
                 [260.0, 262.0, 263.0, 259.0, 256.0, 258.0, 260.0],
                 [0.370, 0.375, 0.381, 0.387, 0.392, 0.396, 0.399]))},
        )
    if episode == 'kinetic_block':
        # 3 PLAYERS (Hero Beach Blocker + Ally Backcourt Cover behind net facing forward vs Opposing Spiker hitting INTO block!):
        return (
            {'rig_id': 'kinetic_ready', 'team': 'ally', 'role': '我方沙滩保护（拦网后方低姿防轻吊打手）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 312.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [208.0, 212.0, 216.0, 220.0, 224.0, 226.0, 228.0],
                 [262.0, 264.0, 265.0, 260.0, 257.0, 260.0, 262.0],
                 [0.350, 0.354, 0.359, 0.364, 0.368, 0.371, 0.374]))},
            {'rig_id': 'kinetic_spike', 'team': 'opponent', 'role': '对手沙滩主攻（网前强攻扣球正撞封网高墙）', 'phase': 'sync_contest',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 430.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_spike_bones(
                 [480.0, 470.0, 456.0, 444.0, 434.0, 428.0, 424.0],
                 [356.0, 344.0, 316.0, 304.0, 322.0, 346.0, 354.0],
                 [0.450, 0.456, 0.465, 0.474, 0.481, 0.486, 0.489]))},
        )
    if episode == 'kinetic_serve':
        # 4 PLAYERS (Behind-baseline longitudinal poolside clay court: Hero Server + Near Guard vs 2 Far Blue-Court Receivers!):
        return (
            {'rig_id': 'kinetic_guard_back', 'team': 'ally', 'role': '我方网前队员（背对镜头面向对场准备发球后进拦防）', 'phase': 'net_read',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 368.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [378.0, 382.0, 386.0, 390.0, 394.0, 396.0, 398.0],
                 [318.0, 320.0, 321.0, 317.0, 314.0, 316.0, 318.0],
                 [0.370, 0.375, 0.380, 0.385, 0.389, 0.392, 0.395]))},
            {'rig_id': 'kinetic_ready', 'team': 'opponent', 'role': '对手左路一传（低姿分腿准备接强发）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 272.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [332.0, 336.0, 340.0, 344.0, 348.0, 350.0, 352.0],
                 [226.0, 228.0, 229.0, 224.0, 221.0, 224.0, 226.0],
                 [0.340, 0.344, 0.349, 0.354, 0.358, 0.361, 0.364]))},
            {'rig_id': 'kinetic_ready_boy', 'team': 'opponent', 'role': '对手右路一传（后区低姿卡位接发）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 276.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [466.0, 462.0, 456.0, 450.0, 446.0, 444.0, 442.0],
                 [230.0, 232.0, 233.0, 228.0, 225.0, 228.0, 230.0],
                 [0.345, 0.349, 0.354, 0.359, 0.363, 0.366, 0.369]))},
        )
    if episode == 'kinetic_quick':
        # 4 PLAYERS (Hero Quick Hitter + Rear-3/4 Cover Teammate facing net vs Late-Chasing Blocker + Far Defender!):
        return (
            {'rig_id': 'kinetic_cover_back', 'team': 'ally', 'role': '我方近场保护（背对镜头面向快攻手低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 386.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [510.0, 506.0, 500.0, 494.0, 490.0, 488.0, 486.0],
                 [336.0, 338.0, 339.0, 334.0, 331.0, 334.0, 336.0],
                 [0.385, 0.390, 0.395, 0.400, 0.404, 0.407, 0.410]))},
            {'rig_id': 'kinetic_block', 'team': 'opponent', 'role': '对手中路拦网（正对快攻急追起跳封堵）', 'phase': 'late_transition',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 318.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [294.0, 298.0, 304.0, 310.0, 316.0, 320.0, 322.0],
                 [248.0, 248.0, 242.0, 228.0, 206.0, 204.0, 222.0],
                 [0.405, 0.410, 0.418, 0.425, 0.430, 0.434, 0.437], phase='late'))},
            {'rig_id': 'kinetic_ready_boy', 'team': 'opponent', 'role': '对手后排自由人（网后左翼低姿蹲守快球）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 322.0, 'depth_dim': 0.92,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [196.0, 200.0, 204.0, 208.0, 212.0, 215.0, 217.0],
                 [274.0, 276.0, 277.0, 272.0, 269.0, 272.0, 274.0],
                 [0.350, 0.354, 0.359, 0.364, 0.368, 0.371, 0.374]))},
        )
    if episode == 'kinetic_tip':
        # 3 PLAYERS (Hero Net Dinker vs Fooled Heavy Blocker + Deep Backcourt Defender!):
        return (
            {'rig_id': 'kinetic_block', 'team': 'opponent', 'role': '对手网前重拦（全力起跳扑空目送轻吊过网）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 308.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [286.0, 290.0, 294.0, 298.0, 302.0, 306.0, 308.0],
                 [236.0, 228.0, 206.0, 196.0, 210.0, 230.0, 236.0],
                 [0.410, 0.415, 0.423, 0.430, 0.435, 0.439, 0.442]))},
            {'rig_id': 'kinetic_ready', 'team': 'opponent', 'role': '对手后排防守（退守深区来不及冲前救轻吊）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 324.0, 'depth_dim': 0.91,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [186.0, 190.0, 194.0, 198.0, 202.0, 204.0, 206.0],
                 [276.0, 278.0, 279.0, 274.0, 271.0, 274.0, 276.0],
                 [0.355, 0.359, 0.364, 0.369, 0.373, 0.376, 0.379]))},
        )
    if episode == 'kinetic_receive':
        # 4 PLAYERS (Hero Passer + Net-Waiting Setter facing passer + Rear-3/4 Approach Wing Hitter facing net vs Opposing Net-Read!):
        return (
            {'rig_id': 'kinetic_wait_set', 'team': 'ally', 'role': '我方网前二传（背靠球网面向一传手双手胸前迎候）', 'phase': 'wait_receive',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 336.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_wait_set_bones(
                 [372.0, 368.0, 364.0, 360.0, 356.0, 354.0, 352.0],
                 [288.0, 290.0, 291.0, 287.0, 282.0, 280.0, 282.0],
                 [0.355, 0.360, 0.366, 0.372, 0.377, 0.381, 0.384]))},
            {'rig_id': 'kinetic_approach_back', 'team': 'ally', 'role': '我方右翼边攻（背对镜头双臂后摆面向球网蓄势冲网）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 388.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_approach_bones(
                 [436.0, 428.0, 423.0, 421.0, 418.0, 412.0, 408.0],
                 [336.0, 341.0, 346.0, 342.0, 333.0, 325.0, 322.0],
                 [0.370, 0.375, 0.380, 0.385, 0.390, 0.394, 0.397]))},
            {'rig_id': 'kinetic_net_read', 'team': 'opponent', 'role': '对手前排拦网（发球已过网，网口盯防迎战一攻）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 316.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_net_read_bones(
                 [506.0, 502.0, 496.0, 490.0, 486.0, 484.0, 482.0],
                 [268.0, 270.0, 271.0, 267.0, 264.0, 266.0, 268.0],
                 [0.375, 0.380, 0.385, 0.390, 0.394, 0.398, 0.400]))},
        )
    if episode == 'kinetic_pipe':
        # 4 PLAYERS (Hero Pipe Attacker + Rear-3/4 Cover Teammate facing net vs Net Blocker + Far Digger!):
        return (
            {'rig_id': 'kinetic_guard_back', 'team': 'ally', 'role': '我方近场保护（背对镜头面向进攻手低姿防拦回弹）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 404.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [396.0, 392.0, 388.0, 384.0, 380.0, 378.0, 376.0],
                 [354.0, 356.0, 357.0, 352.0, 349.0, 352.0, 354.0],
                 [0.375, 0.380, 0.385, 0.390, 0.394, 0.397, 0.400]))},
            {'rig_id': 'kinetic_block', 'team': 'opponent', 'role': '对手网前拦网（同步起跳封堵后三）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 322.0, 'depth_dim': 0.95,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [430.0, 426.0, 420.0, 414.0, 408.0, 404.0, 402.0],
                 [252.0, 244.0, 222.0, 210.0, 224.0, 244.0, 252.0],
                 [0.405, 0.410, 0.418, 0.425, 0.430, 0.434, 0.437]))},
            {'rig_id': 'kinetic_ready', 'team': 'opponent', 'role': '对手后排自由人（深区压低重心防重扣）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 304.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [526.0, 522.0, 518.0, 514.0, 510.0, 508.0, 506.0],
                 [256.0, 258.0, 259.0, 254.0, 251.0, 254.0, 256.0],
                 [0.355, 0.359, 0.364, 0.369, 0.373, 0.376, 0.379]))},
        )
    if episode == 'kinetic_double_block':
        # 4 PLAYERS (Twin Mint Blockers + Far Cover Teammate behind net facing forward vs Near Opposing Spiker!):
        return (
            {'rig_id': 'kinetic_block2', 'team': 'ally', 'role': '我方双人副拦网（同队二号并肩筑墙）', 'phase': 'sync_contest',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 302.0, 'depth_dim': 0.95,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [382.0, 386.0, 392.0, 398.0, 404.0, 408.0, 410.0],
                 [238.0, 230.0, 206.0, 194.0, 208.0, 230.0, 238.0],
                 [0.415, 0.420, 0.428, 0.435, 0.440, 0.444, 0.447], amp=0.65))},
            {'rig_id': 'kinetic_ready', 'team': 'ally', 'role': '我方后排自由人（双人封网后方低姿卡位）', 'phase': 'cover_ready',
             'layer': 'behind_net', 'flip_x': False, 'floor_px_y': 332.0, 'depth_dim': 0.93,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [196.0, 200.0, 204.0, 208.0, 212.0, 215.0, 217.0],
                 [282.0, 284.0, 285.0, 280.0, 277.0, 280.0, 282.0],
                 [0.350, 0.354, 0.359, 0.364, 0.368, 0.371, 0.374]))},
            {'rig_id': 'kinetic_pipe', 'team': 'opponent', 'role': '对手网前主攻（凌空强攻扣球正撞双人墙）', 'phase': 'sync_contest',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 420.0, 'depth_dim': 0.98,
             'splines': build_splines(t7, _kinetic_chibi_jump_bones(
                 [492.0, 482.0, 470.0, 458.0, 448.0, 442.0, 438.0],
                 [348.0, 338.0, 312.0, 300.0, 316.0, 338.0, 348.0],
                 [0.435, 0.442, 0.450, 0.458, 0.464, 0.468, 0.471]))},
        )
    if episode == 'kinetic_backset':
        # 5 PLAYERS (Hero Back-Setter + Rear-3/4 Left Approach Hitter + Rear-3/4 Right Cover facing net
        # vs Fooled Right Blocker jumping early + Grounded Left Net-Read Blocker!):
        return (
            {'rig_id': 'kinetic_approach_back', 'team': 'ally', 'role': '我方左翼边攻（背对镜头双臂后摆全力冲向空网迎扣背传）', 'phase': 'approach_prep',
             'layer': 'front_of_net', 'flip_x': False, 'floor_px_y': 378.0, 'depth_dim': 0.97,
             'splines': build_splines(t7, _kinetic_approach_bones(
                 [198.0, 207.0, 213.0, 215.0, 219.0, 226.0, 231.0],
                 [328.0, 333.0, 338.0, 334.0, 325.0, 317.0, 314.0],
                 [0.375, 0.380, 0.385, 0.390, 0.395, 0.399, 0.402]))},
            {'rig_id': 'kinetic_cover_back', 'team': 'ally', 'role': '我方右路保护（背对镜头面向球网低姿保护）', 'phase': 'cover_ready',
             'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 398.0, 'depth_dim': 0.97,
             'splines': build_splines(t7, _kinetic_ready_bones(
                 [446.0, 442.0, 436.0, 430.0, 426.0, 424.0, 422.0],
                 [348.0, 350.0, 351.0, 346.0, 343.0, 346.0, 348.0],
                 [0.380, 0.385, 0.390, 0.395, 0.399, 0.402, 0.405]))},
            {'rig_id': 'kinetic_block', 'team': 'opponent', 'role': '对手右路拦网（被右路掩护晃骗提前起跳扑空）', 'phase': 'decoy_fooled',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 332.0, 'depth_dim': 0.94,
             'splines': build_splines(t7, _kinetic_block_bones(
                 [484.0, 480.0, 474.0, 470.0, 468.0, 466.0, 464.0],
                 [266.0, 248.0, 222.0, 224.0, 248.0, 266.0, 270.0],
                 [0.395, 0.400, 0.408, 0.415, 0.420, 0.424, 0.427], phase='decoy'))},
            {'rig_id': 'kinetic_net_read', 'team': 'opponent', 'role': '对手左路拦网（看穿背传后网口紧急横移盯防）', 'phase': 'net_read',
             'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 296.0, 'depth_dim': 0.92,
             'splines': build_splines(t7, _kinetic_net_read_bones(
                 [426.0, 422.0, 416.0, 408.0, 400.0, 394.0, 390.0],
                 [250.0, 252.0, 253.0, 249.0, 246.0, 248.0, 250.0],
                 [0.355, 0.360, 0.366, 0.372, 0.377, 0.381, 0.384]))},
        )
    # kinetic_counter — 4 PLAYERS (Hero Digging Libero + Net-Waiting Setter facing libero + Rear-3/4 Approach Wing Hitter facing net vs Opposing Net-Read!):
    return (
        {'rig_id': 'kinetic_wait_set', 'team': 'ally', 'role': '我方网前二传（背靠球网面向自由人迎候防反起球）', 'phase': 'wait_receive',
         'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 350.0, 'depth_dim': 0.98,
         'splines': build_splines(t7, _kinetic_wait_set_bones(
             [382.0, 378.0, 374.0, 370.0, 366.0, 364.0, 362.0],
             [302.0, 304.0, 305.0, 301.0, 296.0, 294.0, 296.0],
             [0.355, 0.360, 0.366, 0.372, 0.377, 0.381, 0.384]))},
        {'rig_id': 'kinetic_approach_back', 'team': 'ally', 'role': '我方反击边攻（背对镜头面向网前双臂后摆助跑转防反）', 'phase': 'approach_prep',
         'layer': 'front_of_net', 'flip_x': True, 'floor_px_y': 398.0, 'depth_dim': 0.98,
         'splines': build_splines(t7, _kinetic_approach_bones(
             [452.0, 444.0, 439.0, 437.0, 434.0, 428.0, 424.0],
             [346.0, 351.0, 356.0, 352.0, 343.0, 335.0, 332.0],
             [0.370, 0.375, 0.380, 0.385, 0.390, 0.394, 0.397]))},
        {'rig_id': 'kinetic_net_read', 'team': 'opponent', 'role': '对手网前拦网（进攻被防起，立即落地网口盯防反击）', 'phase': 'net_read',
         'layer': 'behind_net', 'flip_x': True, 'floor_px_y': 326.0, 'depth_dim': 0.94,
         'splines': build_splines(t7, _kinetic_net_read_bones(
             [504.0, 500.0, 494.0, 488.0, 484.0, 482.0, 480.0],
             [278.0, 280.0, 281.0, 277.0, 274.0, 276.0, 278.0],
             [0.375, 0.380, 0.386, 0.392, 0.396, 0.400, 0.402]))},
    )


@lru_cache(maxsize=32)
def episode_support_cast(episode):
    """Return court-proportion-calibrated supporting teammates/opponents (1-5 total athletes per episode)."""
    cal = EPISODE_PROPORTION_CAL[episode]
    out = []
    for sup in _raw_episode_support_cast(episode):
        mul = cal['far'] if sup['layer'] == 'behind_net' else cal['near']
        jb = 1.0 if sup['phase'] in ('cover_ready', 'approach_prep', 'wait_receive', 'net_read') else cal['jboost']
        scaled = dict(sup)
        scaled['splines'] = _rescale_splines_to_floor(
            sup['rig_id'], sup['splines'], sup['floor_px_y'], mul, jump_boost=jb,
        )
        out.append(scaled)
    return tuple(out)


def _smootherstep(edge0, edge1, x):
    u = float(np.clip((x - edge0) / max(1e-6, edge1 - edge0), 0.0, 1.0))
    return u * u * u * (u * (u * 6.0 - 15.0) + 10.0)


# Eight distinct C2-smooth cinema camera movement profiles across all 24 volleyball scenes!
EPISODE_CAMERA_MOVE = {
    'sunlit_spike':         'impact_push_dutch',
    'sunlit_pipe':          'impact_push_dutch',
    'kinetic_spike':        'impact_push_dutch',
    'kinetic_pipe':         'impact_push_dutch',
    'sunlit_serve':         'serve_whip_track',
    'kinetic_serve':        'serve_whip_track',
    'sunlit_block':         'block_crane_up',
    'kinetic_block':        'block_crane_up',
    'kinetic_double_block': 'block_crane_up',
    'sunlit_dive':          'dive_swoop_reveal',
    'kinetic_dive':         'dive_swoop_reveal',
    'sunlit_cover':         'dive_swoop_reveal',
    'kinetic_counter':      'dive_swoop_reveal',
    'sunlit_set':           'setter_steadicam_orbit',
    'sunlit_backset':       'setter_steadicam_orbit',
    'kinetic_set':          'setter_steadicam_orbit',
    'kinetic_backset':      'setter_steadicam_orbit',
    'sunlit_quick':         'quick_snap_zoom',
    'kinetic_quick':        'quick_snap_zoom',
    'sunlit_slide':         'quick_snap_zoom',
    'sunlit_tip':           'tip_float_crane',
    'kinetic_tip':          'tip_float_crane',
    'sunlit_receive':       'receive_lock_in',
    'kinetic_receive':      'receive_lock_in',
}


def cinema_camera_for_episode(episode, t_norm, t_sec):
    """Return C2-smooth unified 5-DOF cinema camera (zoom, pan_x, pan_y, roll_deg, pitch_tilt, move).

    Moves the entire 3D stage cohesively (backdrop + net + athletes + 3D ball + shadows)
    with zero foot-sliding while creating 8 signature broadcast & cinema camera arcs!
    """
    move = EPISODE_CAMERA_MOVE.get(episode, 'impact_push_dutch')
    is_kinetic = episode.startswith('kinetic_')
    s_in = _smootherstep(0.0, 0.52, t_norm)        # smooth approach -> impact
    s_out = _smootherstep(0.46, 1.0, t_norm)       # smooth impact -> follow-through
    s_full = _smootherstep(0.0, 1.0, t_norm)       # full-clip silky cinema arc
    pulse_c = math.exp(-((t_norm - 0.505) / 0.24) ** 2)

    if move == 'impact_push_dutch':
        # Wide approach -> bold push-in + dynamic dutch roll at contact -> whip-track across net!
        zoom = 1.04 + 0.17 * pulse_c + 0.06 * s_out
        pan_x = -0.042 * (1.0 - s_in) + 0.052 * s_out
        pan_y = 0.024 * (1.0 - s_in) - 0.022 * pulse_c + 0.010 * s_out
        roll = 2.5 * pulse_c - 0.9 * s_out
        pitch = 0.022 * pulse_c - 0.010 * s_out
    elif move == 'serve_whip_track':
        # Tight baseline toss framing -> sweeping lateral whip-pan & lift tracking the jump serve over net!
        zoom = 1.19 - 0.11 * s_out + 0.04 * pulse_c
        pan_x = -0.064 * (1.0 - s_full) + 0.056 * s_out
        pan_y = 0.020 * (1.0 - s_in) - 0.032 * pulse_c - 0.008 * s_out
        roll = -1.6 * (1.0 - s_in) + 2.1 * s_out
        pitch = 0.016 * math.sin(t_norm * math.pi)
    elif move == 'block_crane_up':
        # Low-angle court-level start -> heroic vertical crane-up & punch-in matching the roof block!
        zoom = 1.05 + 0.16 * pulse_c + 0.05 * s_out
        pan_x = 0.022 * (1.0 - s_in) - 0.024 * s_out
        pan_y = 0.036 * (1.0 - s_in) - 0.044 * pulse_c + 0.018 * s_out
        roll = -1.8 * pulse_c + 0.8 * s_out
        pitch = 0.030 * (1.0 - 0.5 * s_out)
    elif move == 'dive_swoop_reveal':
        # High far-court anticipation -> dramatic diagonal swoop down onto diving libero -> crane up with save!
        zoom = 1.06 + 0.14 * pulse_c + 0.03 * s_out
        pan_x = 0.036 * (1.0 - s_in) - 0.036 * pulse_c + 0.024 * s_out
        pan_y = -0.030 * (1.0 - s_in) + 0.034 * pulse_c - 0.016 * s_out
        roll = -2.1 * pulse_c + 0.7 * s_out
        pitch = -0.018 * (1.0 - s_in) + 0.016 * s_out
    elif move == 'setter_steadicam_orbit':
        # Fluid Steadicam orbital arc around the setter swinging crisply toward the surprise attacker!
        dir_x = -1.0 if episode in ('kinetic_backset',) else 1.0
        zoom = 1.05 + 0.13 * pulse_c + 0.05 * s_out
        pan_x = (-0.045 * (1.0 - s_full) + 0.052 * s_out) * dir_x
        pan_y = 0.018 * math.cos(t_norm * math.pi) - 0.018 * pulse_c
        roll = 1.8 * math.sin(t_norm * math.pi * 1.15) * dir_x
        pitch = 0.020 * math.sin(t_norm * math.pi)
    elif move == 'quick_snap_zoom':
        # High-velocity S-curve snap punch-in & upward tilt locking onto the lightning middle quick/slide!
        dir_x = -1.0 if episode == 'kinetic_quick' else 1.0
        zoom = 1.04 + 0.20 * pulse_c + 0.05 * s_out
        pan_x = (-0.025 * (1.0 - s_in) + 0.046 * s_out) * dir_x
        pan_y = 0.026 * (1.0 - s_in) - 0.034 * pulse_c + 0.008 * s_out
        roll = 2.4 * pulse_c * dir_x
        pitch = 0.028 * pulse_c
    elif move == 'tip_float_crane':
        # Weightless elevated crane-over glide floating cleanly above the net alongside the fingertip dink!
        dir_x = -1.0 if episode == 'kinetic_tip' else 1.0
        zoom = 1.08 + 0.10 * pulse_c + 0.03 * s_out
        pan_x = (-0.032 * (1.0 - s_full) + 0.044 * s_out) * dir_x
        pan_y = -0.024 * pulse_c + 0.012 * s_out
        roll = 1.3 * math.sin(t_norm * math.pi) * dir_x
        pitch = -0.024 * (0.5 + 0.5 * pulse_c)
    else:  # receive_lock_in
        # Wide broadcast receive opening -> smooth dolly-in & settle tracking the textbook pass to setter!
        zoom = 1.04 + 0.14 * s_in + 0.02 * s_out
        pan_x = -0.028 * (1.0 - s_in) + 0.036 * s_out
        pan_y = -0.024 * (1.0 - s_in) + 0.026 * pulse_c - 0.012 * s_out
        roll = -1.2 * (1.0 - s_in) + 1.0 * s_out
        pitch = -0.016 * (1.0 - s_in) + 0.012 * s_out

    if is_kinetic:
        # Keep the full floating clay court island crisply framed while still giving vivid cinema energy!
        zoom = 1.0 + (zoom - 1.0) * 0.88
        pan_x *= 0.85
        pan_y *= 0.85
    return float(zoom), float(pan_x), float(pan_y), float(roll), float(pitch), move


def camera_params_for_episode(episode, sw, sh, t_norm, t_sec, shake_xy):
    """Subtle background-vs-foreground 3D depth parallax for the arena & net homography."""
    s_zoom, s_px, s_py, _, s_pitch, _ = cinema_camera_for_episode(episode, t_norm, t_sec)
    # Apply subtle 0.28x background parallax here (main unified cinema camera runs on whole world!)
    zoom = 1.03 + (s_zoom - 1.03) * 0.28
    px = s_px * 0.30
    py = s_py * 0.30
    tilt = s_pitch * 0.45 + 0.008 * math.sin(t_sec * 0.72)
    return zoom, px + shake_xy[0] / sw, py + shake_xy[1] / sh, tilt


def ball_delta_for_episode(ep, tn, contact_t):
    """Authentic court-aligned 3D ball displacement delta relative to contact_3d across all 24 episodes.

    Volleyball physics invariant:
    - All 11 outgoing over-the-net attacks/serves launch strictly upward off contact with realistic
      topspin parabolas so the ENTIRE volleyball sails visibly ABOVE the white top net tape at net
      crossing (ball_z == EPISODE_BALL_NET_Z[ep]), then dives behind the net mesh into far court.
    - All 6 incoming opponent serves/smashes launch behind the far side of the net, arc strictly
      ABOVE the white top net tape as they cross into our near court, plunge onto our libero's
      forearms at contact, and pop cleanly upward on our near side to our waiting setter.
    - All pre-contact setter passes stay strictly on our near side (dz >= 0) so no ball dips behind
      the net before contact.
    """
    bc = max(0.0, contact_t - tn)
    ac = max(0.0, tn - contact_t)

    # --- 12 SUNLIT BALL PHYSICS ---
    if ep == 'sunlit_block':
        # Opposing near-left spiker hammers INTO twin crimson blockers -> stuffed straight down onto near-left floor!
        return np.array([-1.20 * bc, 0.22 * bc + 0.14 * bc * bc, 0.92 * bc], dtype=np.float32) if tn <= contact_t else np.array([-0.68 * ac, -1.78 * ac - 0.45 * ac * ac, 0.95 * ac], dtype=np.float32)
    if ep == 'sunlit_set':
        return np.array([-1.18 * bc, -0.32 * bc + 0.85 * bc * bc, 0.40 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.42 * ac, 0.65 * ac - 0.88 * ac * ac, -0.25 * ac], dtype=np.float32)
    if ep == 'sunlit_serve':
        # Baseline jump serve: clean toss on near side -> explosive topspin arc HIGH OVER white top tape -> plunges behind net mesh!
        return np.array([0.12 * bc, 0.42 * bc - 0.36 * bc * bc, 0.10 * bc], dtype=np.float32) if tn <= contact_t else np.array([2.35 * ac, 7.20 * ac - 15.20 * ac * ac, -1.75 * ac], dtype=np.float32)
    if ep == 'sunlit_dive':
        # Incoming opponent smash arcs HIGH OVER the top tape from far court -> libero pancake dig up on near side!
        return np.array([0.85 * bc, 9.40 * bc - 14.50 * bc * bc, -0.90 * bc], dtype=np.float32) if tn <= contact_t else np.array([0.88 * ac, 1.48 * ac - 0.95 * ac * ac, 0.05 * ac], dtype=np.float32)
    if ep == 'sunlit_quick':
        # Low-angle gym Zone-3 quick pops cleanly OVER the elevated white top tape then slams behind dark net mesh!
        return np.array([-0.82 * bc, -0.35 * bc + 0.42 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.45 * ac, 8.60 * ac - 18.80 * ac * ac, -1.42 * ac], dtype=np.float32)
    if ep == 'sunlit_pipe':
        # Back-row 3m pipe: climbs boldly OVER white top tape past blocker -> fierce topspin dive behind net mesh!
        return np.array([-0.68 * bc, 0.45 * bc - 0.35 * bc * bc, 0.18 * bc], dtype=np.float32) if tn <= contact_t else np.array([2.10 * ac, 8.60 * ac - 18.00 * ac * ac, -1.65 * ac], dtype=np.float32)
    if ep == 'sunlit_tip':
        # Soft fingertip dink arcs high and soft OVER top tape & block -> drops dead behind net mesh!
        return np.array([-0.72 * bc, -0.18 * bc + 0.55 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.40 * ac, 7.80 * ac - 16.20 * ac * ac, -1.25 * ac], dtype=np.float32)
    if ep == 'sunlit_receive':
        # Incoming opponent serve arcs HIGH OVER the top tape -> textbook forearm pass to waiting near setter!
        return np.array([0.92 * bc, 9.40 * bc - 14.80 * bc * bc, -1.35 * bc], dtype=np.float32) if tn <= contact_t else np.array([0.78 * ac, 1.50 * ac - 0.92 * ac * ac, 0.04 * ac], dtype=np.float32)
    if ep == 'sunlit_cover':
        # Incoming opponent tip/rebound arcs HIGH OVER top tape -> sharp cover dig up to waiting near setter!
        return np.array([0.92 * bc, 11.80 * bc - 17.50 * bc * bc, -1.40 * bc], dtype=np.float32) if tn <= contact_t else np.array([0.78 * ac, 1.50 * ac - 0.92 * ac * ac, 0.04 * ac], dtype=np.float32)
    if ep == 'sunlit_slide':
        # Running slide attack clears crisply OVER the rising right-side top tape then snaps down behind net!
        return np.array([-1.05 * bc, 0.15 * bc - 0.25 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.65 * ac, 6.80 * ac - 14.80 * ac * ac, -1.45 * ac], dtype=np.float32)
    if ep == 'sunlit_backset':
        return np.array([-0.95 * bc, -0.25 * bc + 0.72 * bc * bc, 0.35 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.48 * ac, 0.72 * ac - 0.92 * ac * ac, -0.20 * ac], dtype=np.float32)
    if ep == 'sunlit_spike':
        # Near-side setter pass arrives cleanly on near side (dz >= 0) -> high smash clears top tape & dives behind net!
        return np.array([0.78 * bc, -0.16 * bc - 0.32 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.55 * ac, -0.85 * ac - 1.45 * ac * ac, -1.35 * ac], dtype=np.float32)

    # --- 12 KINETIC BALL PHYSICS ---
    if ep == 'kinetic_spike':
        # Low-angle close-up diorama: near-side set -> high smash OVER taller white net top tape -> dives into far yellow court!
        return np.array([0.65 * bc, 0.30 * bc - 0.22 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([2.45 * ac, 8.80 * ac - 15.50 * ac * ac, -1.35 * ac], dtype=np.float32)
    if ep == 'kinetic_set':
        return np.array([-0.75 * bc, -0.22 * bc + 0.72 * bc * bc, 0.28 * bc], dtype=np.float32) if tn <= contact_t else np.array([0.85 * ac, 0.74 * ac - 0.90 * ac * ac, -0.15 * ac], dtype=np.float32)
    if ep in ('kinetic_block', 'kinetic_double_block'):
        return np.array([1.22 * bc, -0.14 * bc + 0.36 * bc * bc, 0.65 * bc], dtype=np.float32) if tn <= contact_t else np.array([1.15 * ac, -0.92 * ac - 0.35 * ac * ac, 0.80 * ac], dtype=np.float32)
    if ep == 'kinetic_serve':
        # Jump serve arcs cleanly HIGH OVER the longitudinal pool net top tape, then plunges behind net into far court!
        return np.array([0.15 * bc, 0.48 * bc - 0.38 * bc * bc, 0.10 * bc], dtype=np.float32) if tn <= contact_t else np.array([3.05 * ac, 7.80 * ac - 14.80 * ac * ac, -1.65 * ac], dtype=np.float32)
    if ep == 'kinetic_quick':
        # Zone-3 quick arcs cleanly OVER the diagonal park net top tape and plunges behind net into far green court!
        return np.array([0.75 * bc, -0.25 * bc + 0.42 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([-2.50 * ac, 5.75 * ac - 12.20 * ac * ac, -1.45 * ac], dtype=np.float32)
    if ep == 'kinetic_tip':
        # Soft fingertip dink arcs cleanly OVER the lavender net top tape and drops dead inside far pink court!
        return np.array([0.65 * bc, -0.18 * bc + 0.52 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([-1.65 * ac, 4.30 * ac - 10.20 * ac * ac, -1.25 * ac], dtype=np.float32)
    if ep in ('kinetic_receive', 'kinetic_counter'):
        # Incoming opponent serve/smash launches from far side, arcs HIGH OVER center diagonal net tape -> forearm pass up!
        return np.array([1.90 * bc, 8.20 * bc - 13.60 * bc * bc, -1.25 * bc], dtype=np.float32) if tn <= contact_t else np.array([0.68 * ac, 1.44 * ac - 0.92 * ac * ac, 0.04 * ac], dtype=np.float32)
    if ep == 'kinetic_pipe':
        # Back-row 3m pipe arcs boldly OVER the diagonal net top tape past blocker, then dives into far court behind net!
        return np.array([-0.55 * bc, 0.42 * bc - 0.30 * bc * bc, 0.16 * bc], dtype=np.float32) if tn <= contact_t else np.array([2.85 * ac, 6.35 * ac - 13.20 * ac * ac, -1.60 * ac], dtype=np.float32)
    if ep == 'kinetic_backset':
        return np.array([0.72 * bc, -0.20 * bc + 0.65 * bc * bc, 0.25 * bc], dtype=np.float32) if tn <= contact_t else np.array([-1.18 * ac, 0.95 * ac - 0.92 * ac * ac, -0.20 * ac], dtype=np.float32)
    # kinetic_dive: incoming opponent spike arcs HIGH OVER diagonal net tape -> acrobatic dig up on near side!
    return np.array([1.10 * bc, 7.40 * bc - 12.20 * bc * bc, -0.95 * bc], dtype=np.float32) if tn <= contact_t else np.array([-0.22 * ac, 1.55 * ac - 1.05 * ac * ac, 0.18 * ac], dtype=np.float32)


# Exact 3D net-plane depth z (in world coordinates where contact_3d sits at z = 0.0 and -z goes across the net).
# Whenever ball_z < EPISODE_BALL_NET_Z[ep], the volleyball (and its trail/rings/shadow) has crossed to the
# far side of the net and is rendered strictly BEHIND the real foreground net overlay & near-court players!
EPISODE_BALL_NET_Z = {
    # Net-front attacks: clear cleanly above white top tape right as they cross behind the net plane!
    'sunlit_spike':         -0.05,
    'sunlit_quick':         -0.14,
    'sunlit_tip':           -0.14,
    'sunlit_slide':         -0.14,
    'kinetic_spike':        -0.18,
    'kinetic_quick':        -0.20,
    'kinetic_tip':          -0.14,
    # Back-row attacks & baseline serves: climb over near half, sail OVER top tape, then dive behind net mesh!
    'sunlit_serve':         -0.32,
    'sunlit_pipe':          -0.26,
    'kinetic_serve':        -0.32,
    'kinetic_pipe':         -0.28,
    # Incoming opponent serves/smashes: launch behind net, arc HIGH OVER top tape, plunge onto near libero!
    'sunlit_dive':          -0.22,
    'sunlit_receive':       -0.32,
    'sunlit_cover':         -0.34,
    'kinetic_dive':         -0.22,
    'kinetic_receive':      -0.28,
    'kinetic_counter':      -0.28,
    # Same-side sets & near-court roof blocks: stay cleanly on the near side of the net!
    'sunlit_set':           -99.0,
    'sunlit_backset':       -99.0,
    'sunlit_block':         -99.0,
    'kinetic_set':          -99.0,
    'kinetic_backset':      -99.0,
    'kinetic_block':        -99.0,
    'kinetic_double_block': -99.0,
}


def ball_net_plane_z(ep):
    """Return the calibrated 3D world-space net plane z-threshold for ball occlusion in episode ep."""
    return float(EPISODE_BALL_NET_Z.get(ep, -99.0))


def select_episode_by_semantics(style, item=None, *, episode=None):
    """Route volleyball highlights cleanly across all 12 unique scenes/actions per style (zero repeats in Top-10!)."""
    if style not in SUITE_3D_EPISODES:
        raise ValueError(f'未知 3D 视觉风格：{style}')
    pool = SUITE_3D_EPISODES[style]
    if episode is not None:
        if episode in pool:
            return episode
        if f'{style}_{episode}' in pool:
            return f'{style}_{episode}'
        raise ValueError(f'未知 3D 剧集：{episode}')

    if not item:
        return pool[0]
    explicit = item.get('episode')
    if explicit in pool:
        return explicit

    title = str(item.get('title', '') or '')
    rank = max(1, int(item.get('rank', 1) or 1))
    t_low = title.lower()

    if any(k in title for k in ('双人拦', '双人封网', '联手封网')) or 'double block' in t_low:
        return 'sunlit_block' if style == 'sunlit' else 'kinetic_double_block'
    if any(k in title for k in ('拦网', '封网', '网前争高', '盖帽')) or any(k in t_low for k in ('block', 'roof')):
        return f'{style}_block'
    if any(k in title for k in ('背传', '晃开')) or 'backset' in t_low or 'back set' in t_low:
        return f'{style}_backset'
    if any(k in title for k in ('背飞', '平拉开', '绕网')) or 'slide' in t_low:
        return 'sunlit_slide' if style == 'sunlit' else 'kinetic_quick'
    if any(k in title for k in ('快攻', '短平', '快球', '三号位')) or 'quick' in t_low:
        return f'{style}_quick'
    if any(k in title for k in ('后三', '后排进攻', '三米线进攻', '后攻')) or 'pipe' in t_low:
        return f'{style}_pipe'
    if any(k in title for k in ('轻吊', '吊球', '巧打', '抹球', '空当')) or any(k in t_low for k in ('tip', 'dink', 'feint')):
        return f'{style}_tip'
    if any(k in title for k in ('一传', '垫球', '接发')) or any(k in t_low for k in ('receive', 'pass', 'bump')):
        return f'{style}_receive'
    if any(k in title for k in ('防反', '反击', '转攻')) or 'counter' in t_low:
        return 'sunlit_cover' if style == 'sunlit' else 'kinetic_counter'
    if any(k in title for k in ('二传', '接力', '续球', '组织', '配合', '托球', '传球')) or any(k in t_low for k in ('set', 'assist', 'toss')):
        return f'{style}_set'
    if any(k in title for k in ('发球', '跳发')) or any(k in t_low for k in ('serve', 'ace')):
        return f'{style}_serve'
    if any(k in title for k in ('救球', '鱼跃', '低球', '极低', '低位', '追到边线', '防守')) or any(k in t_low for k in ('dive', 'dig', 'save')):
        return f'{style}_dive'

    return pool[(rank - 1) % len(pool)]
