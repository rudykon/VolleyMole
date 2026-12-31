"""Ranking counterexamples for spikes, real rally duration and excluded serve errors."""
import copy
from concurrent.futures import Future
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from volleymole.common import APP, read_json
from volleymole.event_pipeline import Discovery, collection_artifacts
from volleymole.events import PREFERENCES, event_categories, score_event, select_events, selection_preferences
from volleymole.rally import score_rally
from volleymole.run_match import argument_parser
from volleymole.schemas import validate_decision
from volleymole.semantic import candidate_fields
from test_events import timeline_event


class SelectionPreferenceTests(unittest.TestCase):
    def setUp(self):
        self.config = read_json(APP/'defaults.json')

    def ids(self, events, collection='highlights', **kwargs):
        return [e['event_id'] for e, _ in select_events(events, collection, 5, **kwargs)]

    def serve(self, start, name):
        e = timeline_event(start=start, end=start+3, event_id=name,
                           event_type='serve_error', laughter_linked=True)
        for score in e['dimensions'].values():
            score['value'] = 4
        return e

    def test_preferences_match_defaults_and_validate_partial_overrides(self):
        self.assertEqual(self.config['event_preferences'], PREFERENCES)
        self.assertEqual(selection_preferences('highlights', {'spike_bonus': 20})['spike_bonus'], 20)
        self.assertEqual(selection_preferences('bloopers'), {})
        with self.assertRaises(ValueError):
            selection_preferences('bloopers', {'serve_error_penalty': 0})
        for overrides in ({'typo': 1}, {'spike_bonus': True}, {'spike_bonus': float('nan')},
                          {'spike_bonus': -1}, {'long_rally_start_sec': 35}, []):
            with self.subTest(overrides=overrides), self.assertRaises(ValueError):
                selection_preferences('highlights', overrides)

    def test_exciting_spike_beats_equally_scored_receive_even_when_later(self):
        ordinary = timeline_event(event_id='receive')
        spike = timeline_event(start=12, end=15, event_id='spike', event_type='spike_rally')
        self.assertEqual(self.ids([ordinary, spike]), ['spike', 'receive'])
        result = score_event(spike, 'highlights')
        self.assertGreater(result['score'], result['base_score'])
        self.assertIn('exciting_spike', result['preference_adjustments'])

    def test_ordinary_or_uncertain_spike_and_title_do_not_get_bonus(self):
        e = timeline_event(event_type='spike', title='精彩暴扣')
        e['dimensions']['action_value']['value'] = 1
        self.assertNotIn('exciting_spike', score_event(e, 'highlights')['preference_adjustments'])
        e['event_type'] = 'rally'; e['dimensions']['action_value']['value'] = 4
        for text in ('疑似扣球，看不清触球', '未见扣球动作', '扣球'):
            e['observations'][0]['text'] = text
            e['observations'][0]['evidence_ids'] = [] if text == '扣球' else ['f']
            self.assertNotIn('exciting_spike', score_event(e, 'highlights')['preference_adjustments'])
        for kind in ('suspected_spike', '疑似扣球', 'not_spike'):
            e['event_type'] = kind
            self.assertNotIn('exciting_spike', score_event(e, 'highlights')['preference_adjustments'])

    def test_cited_spike_observation_can_identify_a_generic_rally(self):
        e = timeline_event(event_type='rally')
        e['observations'][0]['text'] = '队员起跳扣球，对侧拦防后球继续飞行'
        self.assertIn('exciting_spike', score_event(e, 'highlights')['preference_adjustments'])

    def test_long_active_rally_beats_equally_scored_short_rally(self):
        short = timeline_event(event_id='short')
        long = timeline_event(start=12, end=42, event_id='long')
        self.assertEqual(self.ids([short, long]), ['long', 'short'])
        e = copy.deepcopy(long); e['is_rally'] = False
        self.assertNotIn('long_rally', score_event(e, 'highlights')['preference_adjustments'])
        e['is_rally'] = True; e['boundary_complete'] = False
        self.assertNotIn('long_rally', score_event(e, 'highlights')['preference_adjustments'])
        e['boundary_complete'] = True; e['dimensions']['attack_defense']['value'] = 1
        self.assertNotIn('long_rally', score_event(e, 'highlights')['preference_adjustments'])

    def test_padding_and_clip_expansion_cannot_manufacture_long_rally_bonus(self):
        short = timeline_event(clip_start_sec=0, clip_end_sec=100)
        self.assertNotIn('long_rally', score_event(short, 'highlights')['preference_adjustments'])
        def fixture_previews(directory, **kwargs):
            root = Path(directory)/'previews'; root.mkdir(parents=True)
            for label in ('start', 'peak', 'end'):
                (root/f'event_00001_{label}.jpg').write_bytes(b'preview fixture')
        with tempfile.TemporaryDirectory() as tmp, patch('volleymole.media_worker.previews', side_effect=fixture_previews):
            manifest = {'source': {'duration_sec': 100}, 'config': self.config,
                'rallies': [{'start_sec': 0, 'end_sec': 80, 'safe_start_sec': 0, 'safe_end_sec': 82,
                             'tracking_json': 'missing.json'}]}
            decision = collection_artifacts(manifest, {'events': [timeline_event()]}, Path(tmp), 'highlights', 1)
            result = decision['scores']['event_00001']
            self.assertNotIn('long_rally', result['preference_adjustments'])
            self.assertEqual(decision['selected'][0]['clip_end_sec'], 82)

    def test_bonus_cannot_rescue_a_below_threshold_base_score(self):
        e = timeline_event(start=2, end=40, event_type='spike_rally')
        for score in e['dimensions'].values():
            score['value'] = 0
        e['dimensions']['action_value']['value'] = 3
        e['dimensions']['attack_defense']['value'] = 3
        score = score_event(e, 'highlights')
        self.assertLess(score['base_score'], 55)
        self.assertGreaterEqual(score['score'], 55)
        self.assertEqual(self.ids([e]), [])

    def test_serve_errors_are_excluded_even_at_maximum_score(self):
        serve = self.serve(2, 'serve')
        other = copy.deepcopy(serve)
        other.update(start_sec=12, end_sec=15, clip_start_sec=11, clip_end_sec=16,
                     event_id='other', event_type='unexpected_teamwork')
        self.assertEqual(self.ids([serve, other], 'bloopers'), ['other'])
        self.assertEqual(score_event(serve, 'bloopers')['score'], 100)
        self.assertEqual(score_event(serve, 'bloopers')['exclusion_reasons'], ['serve_error'])

    def test_all_sources_exclude_serve_errors_even_with_zero_threshold(self):
        first, second = self.serve(2, 'first'), self.serve(12, 'second')
        second['source_id'] = 'set2'
        other = timeline_event(start=22, end=25, event_id='other')
        other['dimensions']['player_reaction']['value'] = 4
        self.assertEqual(self.ids([second, first, other], 'bloopers', threshold=0), ['other'])
        self.assertEqual(self.ids([first, second], 'bloopers', threshold=0, preferences={}), [])

    def test_preferences_can_be_disabled_without_mutating_inputs(self):
        spike = timeline_event(event_type='spike'); before = copy.deepcopy(spike)
        result = score_event(spike, 'highlights', preferences={'spike_bonus': 0})
        self.assertEqual(result['score'], result['base_score'])
        self.assertEqual(spike, before)

    def test_collection_does_not_fill_shortage_with_serve_errors(self):
        first, second = self.serve(2, 'first'), self.serve(12, 'second')
        config = copy.deepcopy(self.config)
        config['event_score_threshold'] = 0
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {'source': {'duration_sec': 30}, 'config': config, 'rallies': []}
            result = collection_artifacts(manifest, {'events': [first, second]}, tmp, 'bloopers', 5)
        self.assertEqual(result['actual_count'], 0)
        self.assertEqual(result['selected'], [])
        self.assertIsNotNone(result['shortage_reason'])

    def test_render_validation_rejects_a_serve_error_in_a_prepared_decision(self):
        with tempfile.TemporaryDirectory() as tmp:
            manifest = {'source': {'duration_sec': 30}, 'config': self.config, 'rallies': []}
            result = collection_artifacts(manifest, {'events': [timeline_event()]}, tmp, 'bloopers', 5)
            prepared = read_json(Path(tmp)/'match_manifest.json')
            prepared['rallies'][0]['event_type'] = 'serve_error'
            with self.assertRaisesRegex(ValueError, '发球失误'):
                validate_decision(result, prepared, tmp, 1)

    def test_serve_error_fact_is_excluded_even_under_a_generic_event_type(self):
        event = self.serve(2, 'generic')
        event['event_type'] = 'unexpected_ball'
        event['observations'][0]['text'] = '队员发球直接下网，随后队友笑了'
        self.assertEqual(self.ids([event], 'bloopers'), [])

    def test_review_budget_prioritizes_exciting_spike_using_current_preferences(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            args = argument_parser().parse_args(['--video', 'unused', '--model', 'fake',
                '--analysis-cache-dir', str(root/'cache'), '--no-sound-model'])
            discovered = {'results': [], 'failures': [], 'audio': None,
                'audio_features': {'windows': [], 'status': 'unknown'}, 'status': 'complete'}
            with patch.object(Discovery, 'discover', return_value=discovered):
                discovery = Discovery({'duration_sec': 30}, root, args)
                discovery.future.result()
            discovered['results'] = [{'events': [timeline_event(),
                timeline_event(start=12, end=15, event_type='spike_rally')], 'signature': 'coarse'}]
            discovery.future = Future(); discovery.future.set_result(discovered)
            order = []
            def reviews(jobs, *args):
                order.extend(j['candidate']['event_type'] for j in jobs)
                return [], []
            with patch('volleymole.event_pipeline.bounded_map', side_effect=reviews):
                discovery.finish({'config': self.config, 'rallies': []})
            self.assertEqual(order, ['spike_rally', 'unexpected_save'])

    def test_candidate_payload_bounds_actions_but_preserves_spike_and_full_cache_evidence(self):
        rally = {'rally_id': 'r', 'start_sec': 0, 'end_sec': 50, 'safe_start_sec': 0,
            'safe_end_sec': 50, 'duration_sec': 50, 'actions': ['set', 'spike'],
            'ball_metrics': {}, 'rule_score': 80, 'uncertainty': {},
            'action_events': [{'action': 'set', 'start_sec': i} for i in range(30)]}
        rally['action_events'].append({'action': 'spike', 'start_sec': 45})
        bounded = candidate_fields(rally)
        self.assertEqual(len(bounded['action_events']), 12)
        self.assertTrue(any(e['action'] == 'spike' for e in bounded['action_events']))
        self.assertEqual(bounded['action_event_count'], 31)
        self.assertEqual(candidate_fields(rally, full_evidence=True)['action_events'], rally['action_events'])

    def test_serve_type_aliases_and_reception_are_distinguished(self):
        for kind in ('serve_error', 'service-fault', 'failed_serve', 'suspected_serve_error',
                     '发球失误', '发球下网', '发球出界', '发球没有过网', '疑似发球失误'):
            self.assertTrue(event_categories(timeline_event(event_type=kind))['serve_error'], kind)
            self.assertEqual(self.ids([self.serve(2, kind) | {'event_type': kind}], 'bloopers'), [], kind)
        for kind in ('reception_error', 'serve_reception_error', '接发球失误', 'serve_ace', 'spike_error', '不是发球失误'):
            self.assertFalse(event_categories(timeline_event(event_type=kind))['serve_error'], kind)
        self.assertEqual(self.ids([timeline_event(event_type='reception_error')], 'bloopers'), ['event_00001'])

    def test_overlap_and_injury_checks_still_apply_to_non_serve_events(self):
        first = timeline_event(event_id='first'); overlap = timeline_event(start=3, end=6, event_id='overlap')
        self.assertEqual(self.ids([first, overlap], 'bloopers'), ['first'])
        for suspected in (True, None):
            first['injury_suspected'] = suspected
            self.assertEqual(self.ids([first], 'bloopers'), [])

    def test_local_shortlist_prefers_spikes_and_longer_rallies_but_checks_participation(self):
        metrics = {'flight_ratio': .7, 'low_ball_ratio': 0, 'visible_ratio': .9, 'trajectory_changes': 4}
        def score(duration, action, participation=1, mode='rallies'):
            return score_rally(duration, metrics, [{'action': action}], participation, self.config, mode)[0]
        self.assertGreater(score(10, 'spike'), score(10, 'set'))
        self.assertGreater(score(32, 'set'), score(20, 'set'))
        self.assertEqual(score(50, 'set'), score(32, 'set'))
        self.assertLess(score(32, 'spike', .25), score(10, 'set'))
        self.assertEqual(score(32, 'spike', mode='events'), score(10, 'set', mode='events'))


if __name__ == '__main__':
    unittest.main()
