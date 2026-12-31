"""Side Out is reusable without baking in footage, an episode or a workstation."""
import contextlib
from copy import deepcopy
import io
import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from volleymole import broadcast, side_out
from volleymole.design_suites import resolve_design, design_manifest
from volleymole.match_collection import match_argument_parser
from volleymole.presentation import build_timeline, validate_timeline, validate_replay_evidence
from volleymole.run_match import argument_parser
from volleymole.templates import load_template, main, read_template, validate
from volleymole.web.catalog import build_argv


def example(n=5, collection='bloopers', *, replays=True, **options):
    selected = [{'rank':i, 'rally_id':f'r{i}', 'title':f'起跳 · 第{i}球',
                 'clip_start_sec':0., 'clip_end_sec':6.} for i in range(1,n+1)]
    decision = {'collection':collection, 'selected':selected}
    manifest = {'rallies':[{'rally_id':item['rally_id'], 'preview_times_sec':[0,2,5],
                            'action_events':[{'action':'spike','start_sec':2.,'end_sec':2.5,'detection_frames':3}]}
                           for item in selected]}
    venue = side_out.settings(options)
    rows = build_timeline(decision,manifest,'arena-zh',replays=replays,replay_speed=.5,venue=venue)
    for s in rows:
        s.update(design_suite='side-out', path=__file__)
        if 'venue_clip' in s:
            s['gain_db'] = 0.
    report = dict(segments=rows, design_suite='side-out', design_language='zh',
                  title_template='arena-zh', art_theme='manga', transition_style='fade',
                  intro_duration_sec=rows[0]['duration_sec'], expected_duration_sec=rows[-1]['timeline_end_sec'],
                  replay_policy_version=2, replays=replays, replay_speed=.5,
                  venue=venue, venue_mix={'mode':'match-game'}, venue_ledger_sha256=side_out.LEDGER_SHA256)
    return decision, manifest, report


class SideOutTests(unittest.TestCase):
    def test_both_editing_commands_use_one_portable_preset(self):
        doc = load_template('side-out')
        self.assertEqual(doc['options']['quality'],'2160p')
        self.assertFalse({'collection','top_k'} & doc['options'].keys())
        for parser, cmd, param, count in ((argument_parser(), 'run', 'video', 5),
                                           (match_argument_parser(), 'match', 'input_dir', 10)):
            values = {'template':'side-out', param:'data', 'venue_transition':'line', 'venue_score':'court'}
            argv,_ = build_argv(cmd, None, values, lambda path, key:path)
            args = parser.parse_args(argv[1:])
            self.assertEqual(args.top_k,count)
            self.assertEqual(args.quality,'2160p')
            self.assertEqual(side_out.config_from(args)['venue_transition'],'line')
            self.assertEqual(args.template_snapshot['options']['venue_score'],'court')
            self.assertFalse(args.template_snapshot['audio']['enabled'])
        self.assertEqual(resolve_design('side-out','zh'),('manga','arena-zh','fade'))
        self.assertEqual(design_manifest('side-out')['identity'],'side-out-v2')

    def test_project_export_roundtrip_and_switching_suite(self):
        args = argument_parser().parse_args(['--template','side-out','--video','x.mp4','--quality','720p',
                                             '--venue-replay','tape','--venue-mix','lower-6'])
        with tempfile.TemporaryDirectory() as tmp, contextlib.redirect_stdout(io.StringIO()):
            root=Path(tmp)
            (root/'run_config.json').write_text(json.dumps({**args.template_snapshot['options'],
                                                            'template':args.template_snapshot,'video':'private.mov'}))
            main(['export','--from-run',str(root),'--output',str(root/'export.json')])
            doc = read_template(root/'export.json')
            self.assertEqual(doc['options']['venue_replay'],'tape')
            self.assertEqual(doc['options']['venue_mix'],'lower-6')
            self.assertNotIn('private.mov', json.dumps(doc))
        override = argument_parser().parse_args(['--template','side-out','--video','x','--design-suite','archive'])
        self.assertEqual(side_out.config_from(override),{})
        self.assertFalse(side_out.FIELDS.keys() & override.template_snapshot['options'].keys())
        validate(override.template_snapshot)

    def test_invalid_choices_and_paths_are_rejected(self):
        for key in side_out.FIELDS:
            doc = load_template('side-out')
            doc['options'][key] = '../../movie.mp4'
            with self.assertRaises(ValueError):
                validate(doc)
        doc = load_template('side-out')
        doc['options']['design_suite']='archive'
        with self.assertRaises(ValueError):
            validate(doc)
        with tempfile.TemporaryDirectory() as d:
            with self.assertRaisesRegex(ValueError, '缺少 Side Out'):
                side_out.ledger(Path(d))
            p=Path(d)/broadcast.DELIVERY/'SHA256SUMS'
            p.parent.mkdir(parents=True)
            p.write_text('unexpected edition')
            with self.assertRaisesRegex(ValueError, '版本不匹配'):
                side_out.ledger(Path(d))

    def test_series_and_music_follow_actual_selection_not_requested_count(self):
        for k, collection, title, bed in ((10,'highlights','top10','scores/decider/audio/mix/rush.wav'),
                                           (5,'bloopers','fun5','audio/mix/fun5.wav'),
                                           (5,'highlights','rush','scores/decider/audio/mix/rush.wav'),
                                           (3,'bloopers','rush','audio/mix/fun5.wav')):
            decision, manifest, report = example(k,collection)
            rows=report['segments']
            self.assertEqual(rows[0]['plate'],f'portrait/{title}.mp4')
            self.assertEqual(rows[0]['sound'],bed)
            cards=[s for s in rows if s['kind']=='transition']
            self.assertEqual(len(cards),k)
            self.assertNotIn('teaser', {s['kind'] for s in rows})
            self.assertEqual([s['venue_clip'] for s in cards], [broadcast.STINGERS[i%4] for i in range(k)])
            self.assertEqual(cards[0]['display_title'],decision['selected'][-1]['title'])
            self.assertTrue(all(('fun5-' in row['sound'])==(collection=='bloopers') for row in cards))
            self.assertEqual(len({row['score'] for row in cards}),min(k,4))
            validate_timeline(report,decision)
            validate_replay_evidence(report,decision,manifest)
        with self.assertRaisesRegex(ValueError, '不符'):
            example(4,'bloopers',venue_intro='fun5')
        with self.assertRaises(ValueError):
            example(10,'highlights',venue_intro='fun5')

    def test_no_music_and_conditional_replay_stingers(self):
        for enabled in (True,False):
            decision, manifest, report = example(5, replays=enabled, venue_score='court', venue_replay='cycle')
            rows=report['segments']
            self.assertEqual(sum(s['kind']=='stinger' for s in rows),5 if enabled else 0)
            for i,s in enumerate(rows):
                if s['kind']=='stinger':
                    self.assertEqual(rows[i+1]['kind'],'replay')
                    self.assertEqual(s['for_rank'],rows[i+1]['rank'])
                if 'venue_clip' in s:
                    self.assertIn(s['plate'],broadcast.PUBLIC)
                    self.assertIn(s['sound'],broadcast.PUBLIC)
                    self.assertTrue(s['sound'].startswith('scores/court/'))
            validate_timeline(report,decision)
            validate_replay_evidence(report,decision,manifest)

    def test_all_camera_and_cue_combinations_map_to_existing_delivery_names(self):
        for intro in broadcast.INTROS:
            for tune in broadcast.SCORES:
                for setting in broadcast.CARD_SCORES:
                    for shot in broadcast.STINGERS:
                        n,k=(10,'highlights') if intro=='top10' else (5,'bloopers')
                        plan=side_out.compose([{'kind':'transition'},{'kind':'replay','rank':n}],
                                              {'selected':[None]*n,'collection':k},
                                              {'venue_intro':intro,'venue_transition':shot,'venue_replay':shot,
                                               'venue_score':tune,'venue_card_score':setting})
                        self.assertEqual(plan[0]['output_frames'],broadcast.INTROS[intro])
                        for s in plan[:-1]:
                            self.assertIn(s['sound'],broadcast.PUBLIC)
                            self.assertIn(s['plate'],broadcast.PUBLIC)

    def test_invalid_schedule_or_substituted_music_cannot_pass(self):
        d, m, r = example(5,venue_intro='flight',venue_replay='cycle')
        self.assertEqual(r['segments'][1]['timeline_start_frame'],240)
        validate_timeline(r,d)
        for i,key,value in ((0,'venue_clip','rush'),(1,'sound','audio/mix/rush.wav'),(3,'for_rank',1),
                            (0,'output_frames',120),(1,'display_title','替代标题'),(0,'gain_db',4)):
            bad=deepcopy(r)
            bad['segments'][i][key]=value
            with self.assertRaises(ValueError):
                validate_timeline(bad,d)
        broken=deepcopy(r)
        del broken['segments'][3]
        with self.assertRaises(ValueError):
            validate_replay_evidence(broken,d,m)

    def test_title_holds_for_two_seconds_with_moving_highlight(self):
        from volleymole.broadcast_type import Ranking
        for camera in broadcast.STINGERS:
            motion=Ranking(360,640,{'label':'十佳球 · 第十球','title':'贴网拦回','clip':camera})
            alpha=motion.frame(28).getchannel('A').tobytes()
            frames=[motion.frame(side_out.title_frame(i)) for i in range(16,76)]
            self.assertTrue(all(f.getchannel('A').tobytes()==alpha for f in frames))
            self.assertNotEqual(frames[0].tobytes(),frames[24].tobytes())
            self.assertIsNone(motion.frame(side_out.title_frame(90)).getbbox())

    def test_meter_never_boosts_game_or_intro(self):
        _,_,r=example(2,replays=False)
        rows=r['segments']
        sources={s['sound']:s['sound'] for s in rows if 'sound' in s}
        with patch.object(side_out,'_loudness',side_effect=[-21.,-17.,-12.,-24.]):
            levels=side_out.mix(rows,[{'path':'match.mp4'}],sources,'match-game')
        self.assertEqual(levels['rallies_lufs'],-21.)
        self.assertEqual([s['gain_db'] for s in rows if 'sound' in s],[-3.,-6.,0.])

    def test_long_titles_preserve_wording_and_stay_inside_safe_area(self):
        for title in ('长回合拼到最后一球，二传跑向底线接起大力跳发', '网前来回攻防快攻对拉'*4,
                      'DIG IT UP AND SEND IT BACK OVER THE NET'):
            lines=side_out.card_title(title)
            self.assertEqual(''.join(lines.split()),''.join(title.split()))
            self.assertLessEqual(lines.count('\n'),2)
            self.assertFalse(any(s.startswith('，') for s in lines.splitlines()))
            for width,height in ((720,1280),(2160,3840)):
                card=side_out.title_motion(dict(venue_clip='spin',rank_label='十佳球 · 第一球',
                                                display_title=title),width,height)
                x0,y0,x1,y1=card.frame(46).getbbox()
                self.assertGreater(x0,width*.08)
                self.assertLess(x1,width*.92)
                self.assertGreater(y0,0)
                self.assertLess(y1,card.height)
