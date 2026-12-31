"""Deterministic 3D PBR visual suite tests: lighting, motion, transitions & contracts."""
import unittest
import warnings
import numpy as np

from volleymole.design_suites import SuiteCard, design_manifest, get_suite, hero_path, suite_assets, transition_sound
from volleymole.presentation import lively_title
from volleymole.studio_3d import STAGE_H, STAGE_W, SUITE_3D_EPISODES, SUITE_3D_NAMES, prepare_backdrop_hdr, render_3d_stage, select_3d_episode, studio_3d_asset_paths
from volleymole.studio_graphics import SuiteTransitionRenderer


class Studio3DTests(unittest.TestCase):
    def test_all_3d_suites_render_deterministically_without_warnings(self):
        self.assertEqual(SUITE_3D_NAMES, ('sunlit', 'kinetic'))
        with warnings.catch_warnings():
            warnings.simplefilter('error', RuntimeWarning)
            for name in SUITE_3D_NAMES:
                suite = get_suite(name)
                bg = suite.ink if suite.dark else suite.paper
                img_a = render_3d_stage(name, 45, bg)
                img_b = render_3d_stage(name, 45, bg)
                self.assertEqual(img_a.size, (STAGE_W, STAGE_H))
                self.assertEqual(img_a.mode, 'RGBA')
                arr_a = np.asarray(img_a)
                np.testing.assert_array_equal(arr_a, np.asarray(img_b))
                # Top & bottom rows feather smoothly to 0 alpha for zero-seam compositing
                self.assertEqual(int(arr_a[0, :, 3].max()), 0)
                self.assertEqual(int(arr_a[-1, :, 3].max()), 0)
                # Center stage is fully opaque and visually animated across takeoff, peak contact (frame 45), and landing
                self.assertEqual(int(arr_a[STAGE_H // 2, STAGE_W // 2, 3]), 255)
                arr_early = np.asarray(render_3d_stage(name, 16, bg))
                arr_contact = np.asarray(render_3d_stage(name, 45, bg))
                arr_late = np.asarray(render_3d_stage(name, 76, bg))
                self.assertGreater(float(np.abs(arr_early.astype(float) - arr_contact.astype(float)).mean()), 1.0)
                self.assertGreater(float(np.abs(arr_contact.astype(float) - arr_late.astype(float)).mean()), 1.0)
                self.assertGreater(float(np.abs(arr_early.astype(float) - arr_late.astype(float)).mean()), 1.5)

    def test_3d_backdrop_preinversion_matches_card_background_seamlessly(self):
        for name in SUITE_3D_NAMES:
            suite = get_suite(name)
            bg = suite.ink if suite.dark else suite.paper
            backdrop = np.full((STAGE_H, STAGE_W, 3), bg, dtype=np.uint8)
            hdr = prepare_backdrop_hdr(name, backdrop)
            rendered = np.asarray(render_3d_stage(name, 45, bg, backdrop_hdr=hdr))
            # Soft-feathered outer border strip (outside scene_mask) blends seamlessly into card bg
            top_border = rendered[3:7, STAGE_W - 18:STAGE_W - 2, :3].astype(float)
            bot_border = rendered[STAGE_H - 7:STAGE_H - 3, STAGE_W - 18:STAGE_W - 2, :3].astype(float)
            bg_arr = np.array(bg, dtype=float)
            self.assertLess(float(np.abs(top_border - bg_arr).max()), 10.0)
            self.assertLess(float(np.abs(bot_border - bg_arr).max()), 10.0)
            # Interior stage contains the living 3D arena, athlete, and spinning ball (far from flat bg)
            interior = rendered[140:440, 140:580, :3].astype(float)
            self.assertGreater(float(np.abs(interior - bg_arr).mean()), 12.0)

    def test_3d_suite_manifests_assets_sounds_and_transitions(self):
        before = np.full((96, 54, 3), (24, 66, 118), np.uint8)
        card = np.full_like(before, (40, 28, 22))
        after = np.full_like(before, (186, 174, 148))
        for name in SUITE_3D_NAMES:
            suite = get_suite(name)
            manifest = design_manifest(name, 'zh')
            self.assertEqual(manifest['identity'], 'studio-3d-v9')
            self.assertEqual(manifest['motion_revision'], 9)
            self.assertEqual(hero_path({'title': '扣球'}, name).name, 'studio_3d.py')
            tracked = suite_assets(name)
            tracked_names = {p.name for p in tracked}
            self.assertIn('studio_3d.py', tracked_names)
            self.assertIn('studio_3d_repertoire.py', tracked_names)
            self.assertIn('studio_3d_uniforms.py', tracked_names)
            deps = studio_3d_asset_paths(name)
            dep_names = {p.name for p in deps}
            self.assertIn(f'{name}_scene.png', dep_names)
            self.assertIn('rigs.json', dep_names)
            self.assertIn('torso.png', dep_names)
            self.assertIn('head.png', dep_names)
            self.assertGreaterEqual(len(deps), 120)
            for dep in deps:
                self.assertIn(dep, tracked)
            self.assertIn('anoisesrc=', transition_sound(name))
            renderer = SuiteTransitionRenderer(suite, before, card, after)
            np.testing.assert_array_equal(renderer.frame(0), before)
            np.testing.assert_array_equal(renderer.frame(89), after)
            np.testing.assert_array_equal(renderer.frame(45), card)
            for idx in (3, 6, 83, 86):
                self.assertFalse(np.array_equal(renderer.frame(idx), card))

    def test_3d_suite_cards_preserve_static_reading_regions_and_bounds(self):
        item = {'rank': 2, 'title': '长回合起跳对抗与防守站位'}
        for name in SUITE_3D_NAMES:
            suite = get_suite(name)
            for lang in ('zh', 'en'):
                scene = SuiteCard(item, lively_title(item, suite.template(lang)), 10, name, lang)
                mid = scene.frame(45)
                for idx in (11, 15, 75, 78):
                    cur = scene.frame(idx)
                    np.testing.assert_array_equal(mid[:480], cur[:480])
                    np.testing.assert_array_equal(mid[1060:], cur[1060:])
        with self.assertRaises(ValueError):
            render_3d_stage('unknown', 45, (0, 0, 0))
        with self.assertRaises(ValueError):
            render_3d_stage('sunlit', 90, (0, 0, 0))

    def test_c2_skeletal_rigs_have_zero_tremor_and_no_pixel_warping(self):
        from pathlib import Path
        import volleymole.studio_3d as s3d
        source = Path(s3d.__file__).read_text(encoding='utf-8')
        self.assertNotIn('cv2.remap', source)
        rigs_meta = s3d._load_rigs_meta()
        from volleymole.studio_3d_repertoire import EPISODE_HERO_ROLE, HERO_BEHIND_NET_EPISODES
        valid_phases = frozenset((
            'sync_contest', 'late_transition', 'decoy_fooled',
            'cover_ready', 'approach_prep', 'wait_receive', 'net_read',
        ))
        cast_sizes = set()
        for style, episodes in SUITE_3D_EPISODES.items():
            self.assertEqual(len(episodes), 12)
            for ep in episodes:
                hero_rig = s3d.EPISODE_HERO_RIG[ep]
                hero_layer = 'behind_net' if ep in HERO_BEHIND_NET_EPISODES else 'front_of_net'
                self.assertTrue(EPISODE_HERO_ROLE.get(ep), msg=f'{ep} missing hero role')
                bones = s3d._load_rig_bones_premul(ep)
                self.assertGreaterEqual(len(bones), 8)
                self.assertEqual(len(rigs_meta[hero_rig]['bones']), len([k for k in bones if k != 'torso_flip']))
                support_cast = s3d._episode_support_cast(ep)
                total_cast = 1 + len(support_cast)
                self.assertGreaterEqual(total_cast, 1, msg=f'{ep} empty cast')
                self.assertLessEqual(total_cast, 5, msg=f'{ep} exceeds 5 players')
                cast_sizes.add(total_cast)
                # Every episode has a pixel-aligned foreground net occlusion mask and zero cloned rigs in one scene
                self.assertIsNotNone(s3d._load_net_overlay_rgba(ep), msg=f'{ep} missing net overlay')
                cast_rigs = [hero_rig] + [sup['rig_id'] for sup in support_cast]
                self.assertEqual(len(cast_rigs), len(set(cast_rigs)), msg=f'{ep} has duplicate character rig')
                for sup in support_cast:
                    self.assertIn(sup.get('team'), ('ally', 'opponent'), msg=f'{ep} invalid team')
                    self.assertTrue(sup.get('role'), msg=f'{ep} missing actor role')
                    self.assertIn(sup.get('phase'), valid_phases, msg=f'{ep} invalid actor phase')
                    if sup['team'] == 'ally':
                        self.assertEqual(sup['layer'], hero_layer, msg=f'{ep} ally on wrong side of net')
                    else:
                        self.assertNotEqual(sup['layer'], hero_layer, msg=f'{ep} opponent on hero side of net')
                    s_bones = s3d._load_rig_bones_premul(sup['rig_id'])
                    self.assertGreaterEqual(len(s_bones), 8)
                    s_xs, s_ys = [], []
                    for idx in range(0, 90, 3):
                        st = s3d._evaluate_actor_state(
                            sup['rig_id'], sup['splines'], idx, sup['floor_px_y'], flip_x=sup['flip_x']
                        )
                        s_xs.append(float(st['cx']))
                        s_ys.append(float(st['cy']))
                    self.assertLess(float(np.max(np.abs(np.diff(s_xs, 2)))), 3.0, msg=f'{ep}:{sup["rig_id"]} x spike')
                    self.assertLess(float(np.max(np.abs(np.diff(s_ys, 2)))), 4.0, msg=f'{ep}:{sup["rig_id"]} y spike')

                com_xs, com_ys = [], []
                prev_rgba = None
                smooth_moving_steps = 0
                for idx in range(90):
                    st = s3d._evaluate_rig_state(ep, idx, (0.0, 0.0))
                    rgba = s3d._render_rig_rgba(ep, st)
                    ys, xs = np.where(rgba[:, :, 3] > 32)
                    com_xs.append(float(xs.mean()))
                    com_ys.append(float(ys.mean()))
                    if prev_rgba is not None:
                        delta = float(np.abs(rgba.astype(np.float32) - prev_rgba.astype(np.float32)).mean())
                        if delta > 0.04:
                            smooth_moving_steps += 1
                    prev_rgba = rgba

                self.assertGreaterEqual(smooth_moving_steps, 85, msg=f'{ep} stalled')
                vx, vy = np.diff(com_xs), np.diff(com_ys)
                ax, ay = np.diff(vx), np.diff(vy)
                nz_vx, nz_vy = vx[np.abs(vx) > 0.08], vy[np.abs(vy) > 0.08]
                rev_x = int(np.sum(nz_vx[:-1] * nz_vx[1:] < 0)) if len(nz_vx) > 1 else 0
                rev_y = int(np.sum(nz_vy[:-1] * nz_vy[1:] < 0)) if len(nz_vy) > 1 else 0
                self.assertLessEqual(rev_x, 1, msg=f'{ep} horizontal tremor')
                self.assertLessEqual(rev_y, 1, msg=f'{ep} vertical tremor')
                self.assertLess(float(np.max(np.abs(ax))), 1.0, msg=f'{ep} ax spike')
                self.assertLess(float(np.max(np.abs(ay))), 1.0, msg=f'{ep} ay spike')
        # Cast sizes vary naturally across 3-5 players by tactical scenario (not rigidly fixed to one count)
        self.assertGreaterEqual(len(cast_sizes), 3)

    def test_single_ball_contact_and_authentic_offball_roles(self):
        import volleymole.studio_3d as s3d
        from volleymole.studio_3d_repertoire import ALL_RIG_IDS, HERO_BEHIND_NET_EPISODES

        # All 36 unique FK rigs (18 sunlit + 18 kinetic, including 6 front off-ball & 6 rear-3/4 near-court rigs)
        self.assertEqual(len(ALL_RIG_IDS['sunlit']), 18)
        self.assertEqual(len(ALL_RIG_IDS['kinetic']), 18)

        forbidden_phantom_support_rigs = frozenset((
            'sunlit_set', 'sunlit_serve', 'sunlit_receive', 'sunlit_quick', 'sunlit_pipe', 'sunlit_tip', 'sunlit_dive',
            'kinetic_set', 'kinetic_serve', 'kinetic_receive', 'kinetic_quick', 'kinetic_tip', 'kinetic_dive',
        ))
        attack_contest_rigs = frozenset(('sunlit_spike', 'kinetic_spike', 'kinetic_pipe'))
        active_block_rigs = frozenset(('sunlit_block', 'sunlit_block2', 'kinetic_block', 'kinetic_block2'))
        rear_view_rigs = frozenset((
            'sunlit_cover_back', 'sunlit_guard_back', 'sunlit_approach_back',
            'kinetic_cover_back', 'kinetic_guard_back', 'kinetic_approach_back',
        ))
        used_offball_rigs = set()

        for style, episodes in SUITE_3D_EPISODES.items():
            for ep in episodes:
                for sup in s3d._episode_support_cast(ep):
                    rid = sup['rig_id']
                    self.assertNotIn(
                        rid, forbidden_phantom_support_rigs,
                        msg=f'{ep} non-contact actor {rid} uses phantom ball-contact rig',
                    )
                    if rid in attack_contest_rigs:
                        self.assertIn(ep, HERO_BEHIND_NET_EPISODES, msg=f'{ep} unexpected attacking support rig {rid}')
                        self.assertEqual(sup['team'], 'opponent', msg=f'{ep} attacking support rig must be opponent')
                    if rid in active_block_rigs and sup['team'] == 'ally':
                        self.assertIn(ep, HERO_BEHIND_NET_EPISODES, msg=f'{ep} unexpected ally blocker {rid}')
                    # Camera-perspective orientation law:
                    # Near-court allies looking forward toward the net MUST use rear-3/4 back-of-head rigs!
                    if (
                        sup['team'] == 'ally'
                        and sup['layer'] == 'front_of_net'
                        and sup['phase'] in ('cover_ready', 'approach_prep', 'net_read')
                    ):
                        self.assertIn(
                            rid, rear_view_rigs,
                            msg=f'{ep} near-court ally {rid} ({sup["phase"]}) must use rear-3/4 back view facing the net',
                        )
                    # Behind-net actors face toward our near court & camera (never rear-view!)
                    if sup['layer'] == 'behind_net':
                        self.assertNotIn(rid, rear_view_rigs, msg=f'{ep} far-court actor {rid} should face camera, not rear view')
                    used_offball_rigs.add(rid)

        for req in (
            'sunlit_cover_back', 'sunlit_guard_back', 'sunlit_approach_back', 'sunlit_wait_set', 'sunlit_net_read',
            'kinetic_cover_back', 'kinetic_guard_back', 'kinetic_approach_back', 'kinetic_wait_set', 'kinetic_net_read',
        ):
            self.assertIn(req, used_offball_rigs, msg=f'Off-ball rig {req} not used in repertoire')

    def test_ball_crosses_behind_net_occlusion_after_over_net_hits(self):
        import cv2
        from volleymole.studio_3d import (
            STAGE_H,
            STAGE_W,
            _evaluate_rig_state,
            _load_net_overlay_rgba,
            _load_scene_rgb,
            _pixel_to_world_point,
            _scene_camera_homography,
            _world_to_pixel,
        )
        from volleymole.studio_3d_repertoire import (
            EPISODE_BALL_NET_Z,
            EPISODE_PROPORTION_CAL,
            HERO_CONTACT_OFFSETS,
            ball_delta_for_episode,
            ball_net_plane_z,
        )
        contact_t = 45.0 / 89.0
        cam_pos = (0.0, 0.0, 4.6)
        target = (0.0, 0.0, 0.0)
        over_net_hits = frozenset((
            'sunlit_spike', 'sunlit_serve', 'sunlit_quick', 'sunlit_pipe', 'sunlit_tip', 'sunlit_slide',
            'kinetic_spike', 'kinetic_serve', 'kinetic_quick', 'kinetic_pipe', 'kinetic_tip',
        ))
        incoming_receives = frozenset((
            'sunlit_dive', 'sunlit_receive', 'sunlit_cover',
            'kinetic_dive', 'kinetic_receive', 'kinetic_counter',
        ))
        near_side_only = frozenset((
            'sunlit_set', 'sunlit_backset', 'sunlit_block',
            'kinetic_set', 'kinetic_backset', 'kinetic_block', 'kinetic_double_block',
        ))

        def _warped_net_top_y(ep, frame_idx, bx):
            raw = _load_scene_rgb(ep)
            net = _load_net_overlay_rgba(ep)
            self.assertIsNotNone(raw, msg=f'{ep} missing arena backdrop')
            self.assertIsNotNone(net, msg=f'{ep} missing foreground net overlay')
            sh, sw = raw.shape[:2]
            mat = _scene_camera_homography(ep, sw, sh, frame_idx / 89.0, (frame_idx - 45) / 30.0, (0.0, 0.0))
            wa = cv2.warpPerspective(
                net[:, :, 3], mat, (STAGE_W, STAGE_H),
                flags=cv2.INTER_LINEAR, borderMode=cv2.BORDER_CONSTANT, borderValue=0,
            )
            cx = int(round(bx))
            tops = [
                int(np.where(wa[:, x] > 90)[0][0])
                for x in range(max(0, cx - 16), min(STAGE_W, cx + 17))
                if np.any(wa[:, x] > 90)
            ]
            if not tops:
                cols = np.where(wa.max(axis=0) > 90)[0]
                nearest = cols[np.argmin(np.abs(cols - cx))]
                return float(np.where(wa[:, nearest] > 90)[0][0])
            return float(np.median(tops))

        for episodes in SUITE_3D_EPISODES.values():
            for ep in episodes:
                self.assertIn(ep, EPISODE_BALL_NET_Z, msg=f'{ep} missing EPISODE_BALL_NET_Z')
                net_z = ball_net_plane_z(ep)
                cal = EPISODE_PROPORTION_CAL[ep]
                hero_mul = float(cal['hero'])
                travel = float(cal['travel'])
                cs = _evaluate_rig_state(ep, 45)
                hx, hy = cs['contact_stage_xy']
                ox, oy = HERO_CONTACT_OFFSETS[ep]
                c3d = _pixel_to_world_point(hx + ox * hero_mul, hy + oy * hero_mul, cam_pos, target, depth=4.6)

                zs, pxs, pys = [], [], []
                for idx in range(90):
                    pt = c3d + ball_delta_for_episode(ep, idx / 89.0, contact_t) * travel
                    bx, by, _ = _world_to_pixel(pt, cam_pos, target)
                    zs.append(float(pt[2]))
                    pxs.append(bx)
                    pys.append(by)

                self.assertGreaterEqual(zs[45], net_z, msg=f'{ep} ball occluded at contact frame 45')
                self.assertGreaterEqual(min(pys), 40.0, msg=f'{ep} ball clipped above top edge ({min(pys):.1f})')
                self.assertLessEqual(max(pys), 520.0, msg=f'{ep} ball dropped below stage floor ({max(pys):.1f})')

                crossings = [i for i in range(1, 90) if (zs[i - 1] >= net_z) != (zs[i] >= net_z)]
                if ep in over_net_hits:
                    self.assertEqual(len(crossings), 1, msg=f'{ep} expected 1 clean net crossing, got {crossings}')
                    fc = crossings[0]
                    self.assertGreater(fc, 45, msg=f'{ep} ball crossed net before contact at F{fc}')
                    self.assertLess(zs[85], net_z, msg=f'{ep} ball failed to stay behind net after hit')
                    nt_y = _warped_net_top_y(ep, fc, pxs[fc])
                    clearance = nt_y - pys[fc]
                    self.assertGreaterEqual(
                        clearance, 25.0,
                        msg=f'{ep} ball flew under/into net at F{fc}: ball_y={pys[fc]:.1f} vs net_top={nt_y:.1f} (clr={clearance:+.1f}px)',
                    )
                elif ep in incoming_receives:
                    self.assertEqual(len(crossings), 1, msg=f'{ep} expected 1 clean net crossing, got {crossings}')
                    fc = crossings[0]
                    self.assertLess(fc, 45, msg=f'{ep} incoming ball crossed net after contact at F{fc}')
                    self.assertLess(zs[10], net_z, msg=f'{ep} incoming opponent ball did not start behind net')
                    self.assertGreaterEqual(zs[85], net_z, msg=f'{ep} passed ball crossed behind net instead of staying near')
                    nt_y = _warped_net_top_y(ep, fc, pxs[fc])
                    clearance = nt_y - pys[fc]
                    self.assertGreaterEqual(
                        clearance, 25.0,
                        msg=f'{ep} incoming ball flew under/into net at F{fc}: ball_y={pys[fc]:.1f} vs net_top={nt_y:.1f} (clr={clearance:+.1f}px)',
                    )
                else:
                    self.assertIn(ep, near_side_only)
                    self.assertEqual(len(crossings), 0, msg=f'{ep} near-side scene should not cross behind net')
                    self.assertGreaterEqual(zs[10], net_z)
                    self.assertGreaterEqual(zs[85], net_z)

    def test_multi_episode_repertoire_rotates_and_matches_volleyball_skills(self):
        for style, episodes in SUITE_3D_EPISODES.items():
            # Generic titles cycle cleanly through all 12 distinct scenes/characters/actions (zero repeats even in Top-10!)
            routed = [select_3d_episode(style, {'rank': r, 'title': '攻防之间'}) for r in range(1, 13)]
            self.assertEqual(tuple(routed), episodes)
            self.assertEqual(len(set(routed[:10])), 10)
            # Fine-grained 12-action volleyball skill semantic routing
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '网前拦网封死'}), f'{style}_block')
            self.assertEqual(
                select_3d_episode(style, {'rank': 1, 'title': '双人拦网高墙'}),
                'sunlit_block' if style == 'sunlit' else 'kinetic_double_block',
            )
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '二传跳传组织'}), f'{style}_set')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '底线大力跳发'}), f'{style}_serve')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '飞身鱼跃救球'}), f'{style}_dive')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '三号位短平快攻'}), f'{style}_quick')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '后排三米线后三进攻'}), f'{style}_pipe')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '网前轻吊巧打'}), f'{style}_tip')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '一传稳健垫球'}), f'{style}_receive')
            self.assertEqual(select_3d_episode(style, {'rank': 1, 'title': '二传凌空背传'}), f'{style}_backset')
            self.assertEqual(
                select_3d_episode(style, {'rank': 1, 'title': '二号位背飞进攻'}),
                'sunlit_slide' if style == 'sunlit' else 'kinetic_quick',
            )
            self.assertEqual(
                select_3d_episode(style, {'rank': 1, 'title': '防反起球转攻'}),
                'sunlit_cover' if style == 'sunlit' else 'kinetic_counter',
            )
            # Verify all 12 episodes render visually distinct stages at hero frame 45
            suite = get_suite(style)
            bg = suite.ink if suite.dark else suite.paper
            stages = [np.asarray(render_3d_stage(style, 45, bg, episode=ep)) for ep in episodes]
            for i in range(len(stages)):
                for j in range(i + 1, len(stages)):
                    diff = float(np.abs(stages[i].astype(float) - stages[j].astype(float)).mean())
                    self.assertGreater(diff, 6.0, msg=f'{episodes[i]} vs {episodes[j]} too similar')

    def test_zero_time_of_day_wording_in_3d_repertoire_and_gallery(self):
        from pathlib import Path
        root = Path(__file__).resolve().parents[1]
        forbidden = ('夕阳', '午后', '清晨', '凌晨')
        for rel in (
            'src/volleymole/studio_3d_repertoire.py',
            'src/volleymole/studio_3d_uniforms.py',
            'src/volleymole/studio_3d.py',
            'src/volleymole/design_suites.py',
            'scripts/design_gallery.py',
        ):
            text = (root / rel).read_text(encoding='utf-8')
            for bad in forbidden:
                self.assertNotIn(bad, text, msg=f'Forbidden time word "{bad}" found in {rel}')

    def test_team_uniforms_match_allies_and_contrast_opponents(self):
        import volleymole.studio_3d as s3d
        from volleymole.studio_3d_repertoire import ALL_RIG_IDS
        from volleymole.studio_3d_uniforms import (
            EPISODE_TEAM_UNIFORMS,
            UNIFORM_PALETTES,
            recolor_rig_bones_premul,
        )
        for style, episodes in SUITE_3D_EPISODES.items():
            for ep in episodes:
                self.assertIn(ep, EPISODE_TEAM_UNIFORMS, msg=f'{ep} missing uniform pairing')
                ally_u, opp_u = EPISODE_TEAM_UNIFORMS[ep]
                self.assertIn(ally_u, UNIFORM_PALETTES)
                self.assertIn(opp_u, UNIFORM_PALETTES)
                self.assertNotEqual(ally_u, opp_u, msg=f'{ep} allies and opponents share same uniform')
            # Verify every rig recolors cleanly with preserved alpha and deterministic output
            sample_u = 'sunlit_blue' if style == 'sunlit' else 'kinetic_blue'
            alt_u = 'sunlit_red' if style == 'sunlit' else 'kinetic_coral'
            for rid in ALL_RIG_IDS[style]:
                base = s3d._load_rig_bones_premul(rid)
                rec_a = recolor_rig_bones_premul(rid, base, sample_u)
                rec_b = recolor_rig_bones_premul(rid, base, alt_u)
                self.assertEqual(set(rec_a.keys()), set(base.keys()))
                np.testing.assert_allclose(rec_a['torso'][:, :, 3], base['torso'][:, :, 3], atol=1e-4)
                np.testing.assert_allclose(rec_b['torso'][:, :, 3], base['torso'][:, :, 3], atol=1e-4)
                diff = float(np.abs(rec_a['torso'][:, :, :3] - rec_b['torso'][:, :, :3]).mean())
                self.assertGreater(diff, 4.0, msg=f'{rid} torso failed to shift between {sample_u} and {alt_u}')

    def test_court_proportion_calibration_and_floor_grounding(self):
        import volleymole.studio_3d as s3d
        from volleymole.studio_3d_repertoire import (
            EPISODE_HERO_RIG,
            EPISODE_PROPORTION_CAL,
            HERO_BEHIND_NET_EPISODES,
            HERO_FLOOR_Y,
            _raw_hero_motion_splines,
            hero_motion_splines,
        )
        for style, episodes in SUITE_3D_EPISODES.items():
            for ep in episodes:
                self.assertIn(ep, EPISODE_PROPORTION_CAL, msg=f'{ep} missing proportion calibration')
                cal = EPISODE_PROPORTION_CAL[ep]
                self.assertGreaterEqual(cal['hero'], 0.45)
                self.assertLessEqual(cal['hero'], 0.70)
                self.assertGreaterEqual(cal['near'], 0.45)
                self.assertLessEqual(cal['near'], 0.68)
                self.assertGreaterEqual(cal['far'], 0.44)
                self.assertLessEqual(cal['far'], cal['hero'])
                self.assertGreaterEqual(cal['ball_r'], 0.082)
                self.assertLessEqual(cal['ball_r'], 0.120)
                self.assertGreaterEqual(cal['travel'], 0.70)
                self.assertLessEqual(cal['travel'], 1.00)

                # Floor-anchored scaling: grounded feet stay locked to HERO_FLOOR_Y without floating
                raw_sp = _raw_hero_motion_splines(ep)
                cal_sp = hero_motion_splines(ep)
                self.assertAlmostEqual(float(cal_sp['scale'](0.5)) / float(raw_sp['scale'](0.5)), cal['hero'], places=3)
                st0 = s3d._evaluate_rig_state(ep, 0, (0.0, 0.0))
                self.assertLess(abs(float(st0['foot_stage_y']) - float(HERO_FLOOR_Y[ep])), 55.0, msg=f'{ep} floating start feet')

                # Perspective depth harmony: when hero plays front-of-net, behind-net opponents scale smaller in depth
                if ep not in HERO_BEHIND_NET_EPISODES:
                    hero_mid = s3d._evaluate_rig_state(ep, 45, (0.0, 0.0))
                    hero_s = float(hero_mid['iso_scale'])
                    for sup in s3d._episode_support_cast(ep):
                        if sup['layer'] == 'behind_net':
                            sup_mid = s3d._evaluate_actor_state(
                                sup['rig_id'], sup['splines'], 45, sup['floor_px_y'], flip_x=sup['flip_x']
                            )
                            self.assertLess(
                                float(sup_mid['iso_scale']), hero_s,
                                msg=f'{ep}:{sup["rig_id"]} far actor scale >= front hero scale',
                            )

    def test_all_36_rigs_have_zero_detached_limbs_and_zero_interior_seams(self):
        import cv2
        import volleymole.studio_3d as s3d
        from volleymole.studio_3d_uniforms import EPISODE_TEAM_UNIFORMS

        for style, episodes in SUITE_3D_EPISODES.items():
            for ep in episodes:
                ally_u, opp_u = EPISODE_TEAM_UNIFORMS[ep]
                hero_rid = s3d.EPISODE_HERO_RIG.get(ep, ep)
                for f in (0, 22, 45, 68, 89):
                    hst = s3d._evaluate_rig_state(ep, f)
                    actors = [('H:' + hero_rid, s3d._render_rig_rgba(hero_rid, hst, uniform_id=ally_u))]
                    for si, sup in enumerate(s3d._episode_support_cast(ep)):
                        st = s3d._evaluate_actor_state(
                            sup['rig_id'], sup['splines'], f, sup['floor_px_y'], flip_x=sup['flip_x'],
                        )
                        u = ally_u if sup.get('team') == 'ally' else opp_u
                        actors.append((f'S{si}:{sup["rig_id"]}', s3d._render_rig_rgba(sup['rig_id'], st, uniform_id=u)))
                    for name, rgba in actors:
                        a8 = rgba[:, :, 3]
                        sol = (a8 > 30).astype(np.uint8)
                        nf, _, fst, _ = cv2.connectedComponentsWithStats(sol, connectivity=8)
                        isls = [int(fst[l, cv2.CC_STAT_AREA]) for l in range(1, nf) if fst[l, cv2.CC_STAT_AREA] > 20]
                        self.assertEqual(
                            len(isls), 1,
                            msg=f'{ep} F{f:02d} {name} has detached body parts/islands: {isls}',
                        )
                        er = cv2.erode(sol, np.ones((5, 5), np.uint8))
                        semi_int = int(((a8 < 220) & (er > 0)).sum())
                        self.assertLessEqual(
                            semi_int, 25,
                            msg=f'{ep} F{f:02d} {name} has semi-transparent interior seam ({semi_int}px)',
                        )

    def test_zero_actor_overlap_clipping_and_8_cinema_camera_moves(self):
        import volleymole.studio_3d as s3d
        from volleymole.studio_3d_repertoire import (
            EPISODE_CAMERA_MOVE,
            HERO_BEHIND_NET_EPISODES,
            cinema_camera_for_episode,
        )
        from volleymole.studio_3d_uniforms import EPISODE_TEAM_UNIFORMS

        seen_moves = set()
        for style, episodes in SUITE_3D_EPISODES.items():
            for ep in episodes:
                self.assertIn(ep, EPISODE_CAMERA_MOVE)
                seen_moves.add(EPISODE_CAMERA_MOVE[ep])
                # Verify C2-smooth dynamic cinema camera motion (real zoom/pan/roll range, zero spikes!)
                zooms, pxs, pys, rolls = [], [], [], []
                for idx in range(90):
                    z, px, py, r, p, _ = cinema_camera_for_episode(ep, idx / 89.0, (idx - 45) / 30.0)
                    zooms.append(z); pxs.append(px); pys.append(py); rolls.append(r)
                self.assertGreater(max(zooms) - min(zooms), 0.05, msg=f'{ep} static camera zoom')
                self.assertGreater(
                    (max(pxs) - min(pxs)) + (max(pys) - min(pys)), 0.04,
                    msg=f'{ep} static camera pan/crane',
                )
                self.assertLess(float(np.max(np.abs(np.diff(zooms, 2)))), 0.01, msg=f'{ep} camera zoom jerk')
                self.assertLess(float(np.max(np.abs(np.diff(rolls, 2)))), 0.15, msg=f'{ep} camera roll jerk')

                # Verify zero same-layer clipping (<6%) & unobstructed cross-layer silhouettes (<12%)
                ally_u, opp_u = EPISODE_TEAM_UNIFORMS[ep]
                hero_rid = s3d.EPISODE_HERO_RIG.get(ep, ep)
                hero_lyr = 'B' if ep in HERO_BEHIND_NET_EPISODES else 'F'
                for f in (0, 22, 45, 68, 89):
                    hst = s3d._evaluate_rig_state(ep, f)
                    actors = [('H:' + hero_rid, hero_lyr, s3d._render_rig_rgba(hero_rid, hst, uniform_id=ally_u)[:, :, 3] > 60)]
                    for si, sup in enumerate(s3d._episode_support_cast(ep)):
                        st = s3d._evaluate_actor_state(
                            sup['rig_id'], sup['splines'], f, sup['floor_px_y'], flip_x=sup['flip_x'],
                        )
                        u = ally_u if sup.get('team') == 'ally' else opp_u
                        lyr = 'B' if sup['layer'] == 'behind_net' else 'F'
                        actors.append((f'S{si}:{sup["rig_id"]}', lyr, s3d._render_rig_rgba(sup['rig_id'], st, uniform_id=u)[:, :, 3] > 60))
                    for i in range(len(actors)):
                        for j in range(i + 1, len(actors)):
                            inter = int((actors[i][2] & actors[j][2]).sum())
                            if not inter:
                                continue
                            ratio = inter / max(1, min(int(actors[i][2].sum()), int(actors[j][2].sum())))
                            limit = 0.06 if actors[i][1] == actors[j][1] else 0.12
                            self.assertLess(
                                ratio, limit,
                                msg=f'{ep} F{f:02d} {actors[i][0]}({actors[i][1]}) x {actors[j][0]}({actors[j][1]}) overlap={ratio*100:.1f}%',
                            )
        self.assertEqual(len(seen_moves), 8, msg=f'Expected 8 distinct cinema camera moves, got {seen_moves}')


if __name__ == '__main__':
    unittest.main()
