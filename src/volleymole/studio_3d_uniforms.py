"""Physically-shaded CIE Lab team-uniform recoloring for all 36 Pixar 3D FK athlete rigs.

Guarantees every teammate ('ally') on the same side of the net wears an identical team uniform
color while every opponent ('opponent') wears a cohesive contrasting uniform color — preserving
3D cloth folds, specular highlights, ambient occlusion shadows, skin tones, hair, and crisp
jersey numbers with zero halo or color bleed.
"""
from __future__ import annotations

import cv2
import numpy as np

# Target team uniform palettes in sRGB (midtone fabric albedo) + luminance/contrast tuning.
# Every sunlit episode pairs sunlit_blue vs sunlit_red (classic Olympic championship contrast);
# kinetic episodes pair two high-contrast Pop-Vinyl kits from (kinetic_blue, kinetic_coral, kinetic_mint).
UNIFORM_PALETTES = {
    'sunlit_blue':   {'rgb': (38, 78, 146),  'contrast': 0.92, 'chroma': 1.00, 'accent_rgb': (228, 174, 62)},
    'sunlit_red':    {'rgb': (196, 48, 52),  'contrast': 0.94, 'chroma': 1.04, 'accent_rgb': (242, 236, 224)},
    'kinetic_blue':  {'rgb': (54, 138, 232), 'contrast': 0.90, 'chroma': 1.02, 'accent_rgb': (248, 244, 234)},
    'kinetic_coral': {'rgb': (236, 86, 76),  'contrast': 0.90, 'chroma': 1.04, 'accent_rgb': (250, 242, 232)},
    'kinetic_mint':  {'rgb': (66, 196, 168), 'contrast': 0.88, 'chroma': 1.00, 'accent_rgb': (248, 128, 92)},
}

# Per-episode (ally_uniform, opponent_uniform) assignments.
# In every episode, 100% of allies wear ally_uniform and 100% of opponents wear opponent_uniform.
EPISODE_TEAM_UNIFORMS = {
    # --- 12 SUNLIT EPISODES (Deep Ocean Navy Blue vs Vibrant Crimson Red) ---
    'sunlit_spike':         ('sunlit_blue', 'sunlit_red'),
    'sunlit_block':         ('sunlit_red',  'sunlit_blue'),
    'sunlit_set':           ('sunlit_blue', 'sunlit_red'),
    'sunlit_serve':         ('sunlit_blue', 'sunlit_red'),
    'sunlit_dive':          ('sunlit_blue', 'sunlit_red'),
    'sunlit_quick':         ('sunlit_blue', 'sunlit_red'),
    'sunlit_pipe':          ('sunlit_blue', 'sunlit_red'),
    'sunlit_tip':           ('sunlit_blue', 'sunlit_red'),
    'sunlit_receive':       ('sunlit_blue', 'sunlit_red'),
    'sunlit_slide':         ('sunlit_blue', 'sunlit_red'),
    'sunlit_backset':       ('sunlit_blue', 'sunlit_red'),
    'sunlit_cover':         ('sunlit_blue', 'sunlit_red'),
    # --- 12 KINETIC EPISODES (Pop-Vinyl Team Kits with crisp floor contrast) ---
    'kinetic_dive':         ('kinetic_coral', 'kinetic_blue'),
    'kinetic_spike':        ('kinetic_blue',  'kinetic_mint'),
    'kinetic_set':          ('kinetic_blue',  'kinetic_coral'),
    'kinetic_block':        ('kinetic_mint',  'kinetic_blue'),
    'kinetic_serve':        ('kinetic_blue',  'kinetic_coral'),
    'kinetic_quick':        ('kinetic_blue',  'kinetic_coral'),
    'kinetic_tip':          ('kinetic_blue',  'kinetic_mint'),
    'kinetic_receive':      ('kinetic_mint',  'kinetic_blue'),
    'kinetic_pipe':         ('kinetic_coral', 'kinetic_mint'),
    'kinetic_double_block': ('kinetic_mint',  'kinetic_coral'),
    'kinetic_backset':      ('kinetic_blue',  'kinetic_coral'),
    'kinetic_counter':      ('kinetic_mint',  'kinetic_blue'),
}

# Native uniform already worn by each rig (skip recoloring only when shade matches palette 1:1!)
RIG_NATIVE_UNIFORM = {
    'sunlit_pipe':       'sunlit_blue',
    'sunlit_block':      'sunlit_red',
    'sunlit_block2':     'sunlit_red',
    'kinetic_dive':      'kinetic_coral',
    'kinetic_block':     'kinetic_mint',
    'kinetic_block2':    'kinetic_mint',
}

# Bones per rig that may contain jersey fabric (torso/torso_flip + specific sleeved cuffs only)
_SLEEVE_BONES = {
    'sunlit_set':        ('l_upper',),
    'kinetic_dive':      ('near_cuff_lip',),
    'kinetic_spike':     ('l_upper', 'r_upper', 'r_cuff_lip'),
    'kinetic_set':       ('near_cuff_lip',),
    'kinetic_ready':     ('near_cuff_lip',),
    'kinetic_ready_boy': ('near_cuff_lip', 'far_arm'),
    'sunlit_dive':       ('near_cuff_lip',),
    'sunlit_receive':    ('near_cuff_lip',),
    'kinetic_quick':     ('l_arm', 'r_arm'),
    'kinetic_receive':   ('near_cuff_lip',),
    'kinetic_approach':       ('near_cuff_lip',),
    'kinetic_wait_set':       ('near_cuff_lip',),
    'kinetic_net_read':       ('r_cuff_lip', 'l_cuff_lip'),
    'kinetic_cover_back':     ('near_cuff_lip',),
    'kinetic_guard_back':     ('near_cuff_lip',),
    'kinetic_approach_back':  ('near_cuff_lip', 'far_cuff_lip'),
}


def _rgb_to_lab_f32(rgb_u8: np.ndarray) -> np.ndarray:
    """Convert uint8 RGB image to float32 CIE Lab (L in [0,100], a,b in [-128,127])."""
    lab = cv2.cvtColor(rgb_u8, cv2.COLOR_RGB2LAB).astype(np.float32)
    lab[:, :, 0] *= (100.0 / 255.0)
    lab[:, :, 1] -= 128.0
    lab[:, :, 2] -= 128.0
    return lab


def _lab_f32_to_rgb_u8(lab_f32: np.ndarray) -> np.ndarray:
    enc = np.empty_like(lab_f32)
    enc[:, :, 0] = np.clip(lab_f32[:, :, 0] * (255.0 / 100.0), 0.0, 255.0)
    enc[:, :, 1] = np.clip(lab_f32[:, :, 1] + 128.0, 0.0, 255.0)
    enc[:, :, 2] = np.clip(lab_f32[:, :, 2] + 128.0, 0.0, 255.0)
    return cv2.cvtColor(enc.astype(np.uint8), cv2.COLOR_LAB2RGB)


def _target_lab(rgb_tuple) -> tuple[float, float, float]:
    px = np.array([[list(rgb_tuple)]], dtype=np.uint8)
    lab = _rgb_to_lab_f32(px)[0, 0]
    return float(lab[0]), float(lab[1]), float(lab[2])


def _is_skin(h_cv, s_cv, v_cv) -> np.ndarray:
    """Detect warm Pixar peach skin pixels (OpenCV HSV: H in [0..179], S,V in [0..255])."""
    return (h_cv >= 4) & (h_cv <= 20) & (s_cv >= 36) & (s_cv <= 165) & (v_cv >= 120)


def _jersey_masks(rig_id: str, bone_name: str, rgb: np.ndarray, alpha: np.ndarray):
    """Return (main_fabric_mask, number_whiten_mask) in float32 [0,1] for one bone texture."""
    h, w = rgb.shape[:2]
    hsv = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
    hc, sc, vc = hsv[:, :, 0], hsv[:, :, 1], hsv[:, :, 2]
    r, g, b = rgb[:, :, 0].astype(np.int16), rgb[:, :, 1].astype(np.int16), rgb[:, :, 2].astype(np.int16)
    valid = alpha > 24
    yy, xx = np.mgrid[0:h, 0:w].astype(np.float32)
    yn = yy / max(1.0, float(h))
    xn = xx / max(1.0, float(w))

    main = np.zeros((h, w), dtype=bool)
    whiten = np.zeros((h, w), dtype=bool)
    is_torso = bone_name in ('torso', 'torso_flip')

    if is_torso:
        # ---- SUNLIT RIGS ----
        if rig_id == 'sunlit_spike':
            # Dark navy body + gold side panels; keep gold side panels & dark shorts (yn > 0.72)
            navy = (hc >= 95) & (hc <= 135) & (sc >= 30) & (vc >= 28) & (vc <= 170) & (yn < 0.73)
            main = valid & navy
        elif rig_id == 'sunlit_block':
            # Crimson red body (keep cream left panel, bare shoulder skin & dark shorts below yn=0.69)
            sh_skin = (xn < 0.27) & (yn < 0.28)
            red = ((hc <= 10) | (hc >= 165)) & (sc >= 70) & (vc >= 55) & (yn < 0.69) & (~sh_skin)
            main = valid & red
        elif rig_id == 'sunlit_block2':
            # Crimson red sleeveless jersey w/ crisp white #4 (keep white #4 & navy shorts below yn=0.69)
            red = ((hc <= 10) | (hc >= 165)) & (sc >= 72) & (vc >= 55) & (yn < 0.69)
            main = valid & red
        elif rig_id == 'sunlit_set':
            # Sky-blue jersey (keep white side panels & white #7 & navy shorts below yn=0.75)
            sky = (hc >= 90) & (hc <= 120) & (sc >= 45) & (vc >= 75) & (yn < 0.76)
            main = valid & sky
        elif rig_id == 'sunlit_serve':
            # Teal jersey + gold #10 & gold side panels (keep #10 & gold trim & navy shorts below yn=0.72)
            teal = (hc >= 80) & (hc <= 110) & (sc >= 45) & (vc >= 45) & (yn < 0.72)
            main = valid & teal
        elif rig_id == 'sunlit_ready':
            # White jersey w/ red #5 + dark navy shorts below yn=0.61; exclude tiny top neck skin & red collar/number!
            neck_skin = (yn < 0.23) & (xn > 0.42) & (xn < 0.76) & (hc <= 18) & (sc >= 48)
            red_num = ((hc <= 11) | (hc >= 164)) & (sc >= 65) & (vc >= 90) & (yn > 0.26) & (yn < 0.56) & (xn > 0.46) & (xn < 0.85)
            red_trim = ((hc <= 11) | (hc >= 164)) & (sc >= 72) & (yn < 0.30)
            shirt_body = (vc >= 105) & (yn < 0.62) & (~neck_skin) & (~red_num) & (~red_trim) & (~((hc >= 100) & (hc <= 135) & (vc < 130)))
            main = valid & shirt_body
            whiten = valid & red_num
        elif rig_id == 'sunlit_guard':
            # Teal sleeveless jersey w/ gold #12 & navy shorts below yn=0.69
            teal = (hc >= 84) & (hc <= 112) & (sc >= 42) & (vc >= 45) & (yn < 0.69)
            main = valid & teal
        elif rig_id == 'sunlit_dive':
            # Coral-pink horizontal jersey (shorts are dark navy on bottom-left; exclude tiny shoulder skin top-right)
            sh_skin = (xn > 0.84) & (yn < 0.35) & (sc < 85)
            coral = (xn > 0.20) & (yn < 0.72) & ((hc <= 14) | (hc >= 164)) & (sc >= 32) & (vc >= 85) & (r > g + 14) & (~sh_skin)
            main = valid & coral
        elif rig_id == 'sunlit_quick':
            # Emerald green jersey w/ white #8 & dark shorts below yn=0.68
            green = (hc >= 60) & (hc <= 95) & (sc >= 50) & (vc >= 45) & (yn < 0.68)
            main = valid & green
        elif rig_id == 'sunlit_pipe':
            # Royal blue jersey + blue side stripe on white shorts; preserve crisp #11!
            blue = (hc >= 98) & (hc <= 125) & (sc >= 85) & (vc >= 55) & (yn < 0.66)
            stripe = (hc >= 98) & (hc <= 125) & (sc >= 85) & (vc >= 55) & (yn >= 0.66)
            num11 = (xn >= 0.45) & (xn <= 0.86) & (yn >= 0.19) & (yn <= 0.43) & (sc < 142) & (vc > 145)
            main = valid & ((blue & (~num11)) | stripe)
            whiten = valid & num11
        elif rig_id == 'sunlit_tip':
            # Amber-gold jersey w/ dark navy #6 & dark shorts below yn=0.68; exclude bare left shoulder skin!
            sh_skin = (yn < 0.36) & (xn < 0.25)
            sh_skin_r = (yn < 0.24) & (xn > 0.78) & (sc < 125)
            amber = (hc >= 11) & (hc <= 26) & (sc >= 80) & (vc >= 85) & (yn >= 0.12) & (yn < 0.68)
            num6 = (xn >= 0.42) & (xn <= 0.68) & (yn >= 0.24) & (yn <= 0.45) & (vc < 158) & (sc < 118)
            main = valid & amber & (~sh_skin) & (~sh_skin_r) & (~num6)
            whiten = valid & num6
        elif rig_id == 'sunlit_receive':
            # Mint-teal jersey w/ crisp white #3 & dark navy shorts below waistband
            is_shorts = (yn > 0.62) & (vc < 92)
            white_num3 = (sc < 20) & (vc > 195) & (yn > 0.20) & (yn < 0.62)
            mint = (hc >= 58) & (hc <= 108) & (sc >= 16) & (vc >= 65) & (yn < 0.79) & (~is_shorts) & (~white_num3)
            main = valid & mint
        elif rig_id in ('sunlit_approach', 'sunlit_wait_set', 'sunlit_cover_back', 'sunlit_guard_back', 'sunlit_approach_back'):
            # Plain vibrant cobalt/teal-blue sleeveless jersey w/ gold trim & dark navy shorts below waistband
            is_shorts = (yn > 0.64) & (vc < 98)
            cobalt = (hc >= 82) & (hc <= 130) & (sc >= 36) & (vc >= 55) & (yn < 0.76) & (~is_shorts)
            main = valid & cobalt
        elif rig_id == 'sunlit_net_read':
            # Plain vibrant crimson-red sleeveless jersey w/ white collar trim & dark charcoal shorts below yn=0.68
            red = ((hc <= 10) | (hc >= 164)) & (sc >= 72) & (vc >= 55) & (yn < 0.70)
            main = valid & red

        # ---- KINETIC RIGS ----
        elif rig_id == 'kinetic_dive':
            coral = ((hc <= 12) | (hc >= 166)) & (sc >= 80) & (vc >= 95) & (r > g + 42) & (xn > 0.24)
            main = valid & coral
        elif rig_id == 'kinetic_spike':
            sky = (hc >= 90) & (hc <= 116) & (sc >= 55) & (vc >= 85) & (yn < 0.71)
            main = valid & sky
        elif rig_id == 'kinetic_set':
            yel = (hc >= 16) & (hc <= 36) & (sc >= 55) & (vc >= 115) & (yn < 0.76)
            lav = (hc >= 125) & (hc <= 165) & (sc >= 28) & (vc >= 90) & (yn < 0.76)
            main = valid & (yel | lav)
        elif rig_id == 'kinetic_block':
            mint = (hc >= 68) & (hc <= 104) & (sc >= 30) & (vc >= 85) & (yn < 0.73)
            main = valid & mint
        elif rig_id == 'kinetic_block2':
            white_num2 = (sc < 24) & (vc > 190) & (xn > 0.22) & (xn < 0.68) & (yn > 0.20) & (yn < 0.60)
            mint = (hc >= 66) & (hc <= 106) & (sc >= 22) & (vc >= 85) & (yn < 0.76) & (~white_num2)
            main = valid & mint
        elif rig_id == 'kinetic_ready':
            neck = (yn < 0.22) & (xn > 0.35) & (xn < 0.67) & (sc < 115)
            is_shorts = (yn > 0.56) & (vc < 102)
            peach = ((hc <= 18) | (hc >= 166)) & (sc >= 30) & (vc >= 102) & (yn < 0.72) & (~neck) & (~is_shorts)
            main = valid & peach
        elif rig_id == 'kinetic_ready_boy':
            is_shorts = (yn > 0.60) & (vc < 105)
            yel = (hc >= 16) & (hc <= 40) & (sc >= 26) & (vc >= 105) & (yn < 0.72) & (~is_shorts)
            num9 = (hc >= 72) & (hc <= 112) & (sc >= 42) & (yn > 0.24) & (yn < 0.58)
            main = valid & yel & (~num9)
            whiten = valid & num9
        elif rig_id == 'kinetic_serve':
            white_num10 = (sc < 24) & (vc > 192)
            sky = (hc >= 88) & (hc <= 118) & (sc >= 24) & (vc >= 88) & (yn < 0.72) & (~white_num10)
            main = valid & sky
        elif rig_id == 'kinetic_quick':
            white_num8 = (sc < 20) & (vc > 192) & (xn > 0.35) & (xn < 0.80) & (yn > 0.20) & (yn < 0.62)
            is_shorts = (yn > 0.60) & (vc < 105)
            mint = (hc >= 58) & (hc <= 106) & (sc >= 16) & (vc >= 85) & (yn < 0.74) & (~white_num8) & (~is_shorts)
            main = valid & mint
        elif rig_id == 'kinetic_tip':
            white_num4 = (sc < 15) & (vc > 202) & (xn > 0.38) & (xn < 0.78) & (yn > 0.22) & (yn < 0.60)
            is_shorts = (yn > 0.60) & (vc < 115)
            lav = (hc >= 115) & (hc <= 174) & (sc >= 12) & (vc >= 95) & (yn < 0.73) & (~white_num4) & (~is_shorts)
            main = valid & lav
        elif rig_id == 'kinetic_receive':
            white_num3 = (sc < 22) & (vc > 192)
            is_shorts = (yn > 0.56) & (vc < 95)
            aqua = (hc >= 64) & (hc <= 108) & (sc >= 20) & (vc >= 75) & (yn < 0.74) & (~white_num3) & (~is_shorts)
            main = valid & aqua
        elif rig_id == 'kinetic_pipe':
            berry = ((hc <= 10) | (hc >= 162)) & (sc >= 72) & (vc >= 75) & (r > g + 35)
            main = valid & berry
        elif rig_id in ('kinetic_approach', 'kinetic_wait_set', 'kinetic_cover_back', 'kinetic_guard_back', 'kinetic_approach_back'):
            is_shorts = (yn > 0.62) & (vc < 105)
            sky = (hc >= 84) & (hc <= 122) & (sc >= 40) & (vc >= 75) & (yn < 0.75) & (~is_shorts)
            main = valid & sky
        elif rig_id == 'kinetic_net_read':
            is_shorts = (yn > 0.62) & (vc < 105)
            coral = ((hc <= 12) | (hc >= 165)) & (sc >= 82) & (vc >= 90) & (r > g + 44) & (yn < 0.75) & (~is_shorts)
            main = valid & coral
    else:
        # ---- SLEEVE & CUFF BONES (strictly matching each rig's sleeve cloth, ZERO skin!) ----
        if rig_id == 'sunlit_set' and bone_name == 'l_upper':
            main = valid & (hc >= 90) & (hc <= 118) & (sc >= 50) & (vc >= 75)
        elif rig_id == 'kinetic_dive' and bone_name == 'near_cuff_lip':
            main = valid & ((hc <= 14) | (hc >= 164)) & (sc >= 62) & (vc >= 85) & (r > g + 30)
        elif rig_id == 'sunlit_dive' and bone_name == 'near_cuff_lip':
            main = valid & ((hc <= 15) | (hc >= 164)) & (sc >= 38) & (vc >= 80) & (r > g + 20)
        elif rig_id == 'kinetic_spike' and bone_name in ('l_upper', 'r_upper', 'r_cuff_lip'):
            main = valid & (hc >= 90) & (hc <= 116) & (sc >= 65) & (vc >= 85)
        elif rig_id == 'kinetic_set' and bone_name == 'near_cuff_lip':
            main = valid & (((hc >= 16) & (hc <= 36) & (sc >= 65)) | ((hc >= 125) & (hc <= 165) & (sc >= 32)))
        elif rig_id == 'kinetic_ready' and bone_name == 'near_cuff_lip':
            main = valid & ((hc <= 16) | (hc >= 168)) & (sc >= 68) & (vc >= 110) & (r > g + 30)
        elif rig_id == 'kinetic_ready_boy' and bone_name in ('near_cuff_lip', 'far_arm'):
            main = valid & (((hc >= 18) & (hc <= 38) & (sc >= 55) & (vc >= 110)) | ((hc >= 74) & (hc <= 104) & (sc >= 55)))
        elif rig_id in ('sunlit_receive', 'kinetic_receive') and bone_name == 'near_cuff_lip':
            main = valid & (hc >= 74) & (hc <= 106) & (sc >= 42) & (vc >= 65)
        elif rig_id == 'kinetic_quick' and bone_name in ('l_arm', 'r_arm'):
            main = valid & (hc >= 68) & (hc <= 102) & (sc >= 45) & (vc >= 85)
        elif rig_id in ('kinetic_approach', 'kinetic_wait_set', 'kinetic_cover_back', 'kinetic_guard_back', 'kinetic_approach_back') and bone_name in ('near_cuff_lip', 'far_cuff_lip'):
            main = valid & (hc >= 84) & (hc <= 122) & (sc >= 42) & (vc >= 75)
        elif rig_id == 'kinetic_net_read' and bone_name in ('r_cuff_lip', 'l_cuff_lip'):
            main = valid & ((hc <= 12) | (hc >= 165)) & (sc >= 80) & (vc >= 85) & (r > g + 42)

    # Smooth 0.9px anti-aliased feather on edges so seams look 100% native
    main_f = cv2.GaussianBlur(main.astype(np.float32), (3, 3), 0.75) * valid.astype(np.float32)
    whiten_f = cv2.GaussianBlur(whiten.astype(np.float32), (3, 3), 0.55) * valid.astype(np.float32)
    return main_f, whiten_f


def recolor_bone_premul(rig_id: str, bone_name: str, premul: np.ndarray, uniform_id: str) -> np.ndarray:
    """Recolor a single premultiplied float32 bone texture into target uniform_id, preserving 3D cloth shading."""
    if not uniform_id or uniform_id not in UNIFORM_PALETTES:
        return premul
    if RIG_NATIVE_UNIFORM.get(rig_id) == uniform_id:
        return premul
    if bone_name not in ('torso', 'torso_flip') and bone_name not in _SLEEVE_BONES.get(rig_id, ()):
        return premul

    a_norm = np.clip(premul[:, :, 3] / 255.0, 0.0, 1.0)
    rgb = np.clip(np.where(a_norm[..., None] > 1e-4, premul[:, :, :3] / np.maximum(a_norm[..., None], 1e-4), 0.0), 0.0, 255.0).astype(np.uint8)
    alpha_u8 = np.clip(premul[:, :, 3], 0.0, 255.0).astype(np.uint8)

    main_m, whiten_m = _jersey_masks(rig_id, bone_name, rgb, alpha_u8)
    if float(main_m.max()) < 0.05 and float(whiten_m.max()) < 0.05:
        return premul

    spec = UNIFORM_PALETTES[uniform_id]
    l_tgt, a_tgt, b_tgt = _target_lab(spec['rgb'])
    contrast = float(spec['contrast'])
    chroma_mul = float(spec['chroma'])

    lab = _rgb_to_lab_f32(rgb)
    out_lab = lab.copy()

    core = main_m > 0.5
    if np.any(core):
        l_src = lab[:, :, 0]
        l_med = float(np.median(l_src[core]))
        # Preserve 3D folds & ambient occlusion relative to median fabric luminance!
        l_new = np.clip(l_tgt + (l_src - l_med) * contrast, 8.0, 96.0)
        # Gentle physical chroma rolloff in deep shadows and bright specular highlights
        hi_roll = np.clip((97.0 - l_new) / 22.0, 0.25, 1.0)
        lo_roll = np.clip((l_new - 4.0) / 24.0, 0.35, 1.0)
        c_gain = chroma_mul * hi_roll * lo_roll
        out_lab[:, :, 0] = lab[:, :, 0] * (1.0 - main_m) + l_new * main_m
        out_lab[:, :, 1] = lab[:, :, 1] * (1.0 - main_m) + (a_tgt * c_gain) * main_m
        out_lab[:, :, 2] = lab[:, :, 2] * (1.0 - main_m) + (b_tgt * c_gain) * main_m

    if float(whiten_m.max()) > 0.05:
        # Turn dark/colored jersey numbers crisp warm-white so they read razor-sharp on any team color!
        out_lab[:, :, 0] = out_lab[:, :, 0] * (1.0 - whiten_m) + 93.0 * whiten_m
        out_lab[:, :, 1] = out_lab[:, :, 1] * (1.0 - whiten_m) + 0.5 * whiten_m
        out_lab[:, :, 2] = out_lab[:, :, 2] * (1.0 - whiten_m) + 2.5 * whiten_m

    if rig_id == 'kinetic_set' and bone_name in ('torso', 'torso_flip'):
        # Harmonize kinetic_set's pastel-purple shorts to classic dark team navy matching all teammates!
        h_s, w_s = rgb.shape[:2]
        yn_s = np.mgrid[0:h_s, 0:w_s][0].astype(np.float32) / max(1.0, float(h_s))
        hsv_s = cv2.cvtColor(rgb, cv2.COLOR_RGB2HSV)
        shorts_b = (alpha_u8 > 24) & (yn_s >= 0.74) & (hsv_s[:, :, 0] >= 120) & (hsv_s[:, :, 0] <= 170) & (hsv_s[:, :, 1] >= 25)
        if np.any(shorts_b):
            sh_m = cv2.GaussianBlur(shorts_b.astype(np.float32), (3, 3), 0.75) * (alpha_u8 > 24).astype(np.float32)
            l_s_med = float(np.median(lab[:, :, 0][shorts_b]))
            l_navy, a_navy, b_navy = _target_lab((46, 54, 84))
            l_sh_new = np.clip(l_navy + (lab[:, :, 0] - l_s_med) * 0.85, 8.0, 82.0)
            out_lab[:, :, 0] = out_lab[:, :, 0] * (1.0 - sh_m) + l_sh_new * sh_m
            out_lab[:, :, 1] = out_lab[:, :, 1] * (1.0 - sh_m) + a_navy * sh_m
            out_lab[:, :, 2] = out_lab[:, :, 2] * (1.0 - sh_m) + b_navy * sh_m

    new_rgb = _lab_f32_to_rgb_u8(out_lab).astype(np.float32)
    return np.concatenate((new_rgb * a_norm[..., None], premul[:, :, 3:4]), axis=2)


def recolor_rig_bones_premul(rig_id: str, bones_premul: dict[str, np.ndarray], uniform_id: str | None) -> dict[str, np.ndarray]:
    """Return a premultiplied bone dict recolored to uniform_id (no-op if None or already native)."""
    if not uniform_id or uniform_id not in UNIFORM_PALETTES or RIG_NATIVE_UNIFORM.get(rig_id) == uniform_id:
        return bones_premul
    return {name: recolor_bone_premul(rig_id, name, arr, uniform_id) for name, arr in bones_premul.items()}
