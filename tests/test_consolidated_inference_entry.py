"""Contracts between four-model inference, the shared cache and the editor."""
import io
import json
import os
from pathlib import Path
import tempfile
from types import SimpleNamespace
import unittest
from unittest.mock import patch

from volleymole.adapters import cached_action_evidence, inference_signature, ingest_shared, validate_cache
from volleymole.common import identity, read_json, save_json
from volleymole.consolidated_inference import check_shared_options, write_editor_evidence


class ConsolidatedEntryTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name)
        self.video = self.root/'video.bin'
        self.video.write_bytes(b'editor fixture')
        self.bundle = self.root/'models'
        self.bundle.mkdir()
        self.manifest = {'models':{'court_perception':{'model_id':'court'}, 'rally_sequence':{
            'model_id':'rally', 'primary':'rally.pt', 'files':{'rally.pt':{'sha256':'a'*64}}}}}
        save_json(self.bundle/'manifest.json', self.manifest)
        self.source = {'path':str(self.video), 'identity':identity(self.video), 'duration_sec':.04}
        self.registry = SimpleNamespace(directory=self.bundle, consolidated=self.manifest, entries=self.manifest['models'])

    def write_evidence(self, out, regular=True, partial=False, kind='shared'):
        clock = {'time_s':0., 'source_time_s':0., 'frame':0, 'pts':0, 'time_base':[1, 25]}
        track = {'Visibility':0, 'X':-1., 'Y':-1., 'Radius':0., 'Confidence':0.}
        observation = {'track':track, 'actions':[], 'players':[], 'auxiliary':[],
                       'selected_ball_source':'auxiliary_ball_detector', 'selected_ball_box':None}
        window = {'state':'no-play','probabilities':{'no-play':1.},'first_frame':0,'last_frame':0,'sampled_frames':[0]}
        spool = io.StringIO(json.dumps(observation))
        write_editor_evidence(out, spool, self.source, [window], [], [clock], self.manifest, self.bundle, partial, regular, kind)

    def test_formal_outputs_keep_source_clock_and_validate_raw_artifacts(self):
        out = self.root/'infer'
        self.write_evidence(out)
        row = json.loads((out/'analytics/detections.jsonl').read_text())
        self.assertEqual(row['auxiliary_ball_status'], 'ran_vball_missing')
        self.assertEqual(row['time_base'], [1, 25])
        self.assertEqual((out/'tracking/source_pts.csv').read_text(), '0.000000000\n')
        action = cached_action_evidence(out, self.source)
        self.assertEqual(read_json(action)['covered_end_sec'], .04)
        validate_cache(self.video, out/'analytics', 'analytics')
        (out/'analytics/detections.jsonl').write_text('{}\n')
        with self.assertRaisesRegex(ValueError,'Modified cache'):
            validate_cache(self.video, out/'analytics', 'analytics')
        save_json(action, dict(read_json(action), events=[], extra='modified'))
        with self.assertRaisesRegex(ValueError,'Modified cache'):
            cached_action_evidence(out, self.source)

    def test_unsupported_clock_and_partial_do_not_claim_full_action_coverage(self):
        out = self.root/'prefix'
        self.write_evidence(out, regular=False, partial=True)
        action = read_json(out/'action-evidence.json')
        self.assertEqual(action['status'],'unsupported')
        self.assertEqual(action['finalized_frames'],0)
        self.assertIsNone(action['covered_end_sec'])
        with self.assertRaisesRegex(ValueError,'Partial smoke'):
            validate_cache(self.video,out/'tracking','tracking')

    def test_shared_cache_reuses_generated_actions_and_pins_candidate(self):
        with patch('importlib.metadata.version', return_value='test'):
            signature = inference_signature(self.source['identity'], self.registry, 'cpu')
        self.assertIn('consolidated_inference.py', signature['code'])
        self.assertIn('consolidated_manifest_sha256', signature)
        self.assertFalse(signature['half'])

        def worker(command, log):
            self.assertNotIn('--half', command)
            cached = Path(command[command.index('--output')+1])
            self.write_evidence(cached)
            save_json(cached/'provenance.json', {'mode':'consolidated_shared_models'})
            save_json(cached/'telemetry.json', {})

        actions = []
        with patch('volleymole.adapters.run', side_effect=worker) as run:
            for label, expected in [('first','complete'), ('second','reused')]:
                directory = self.root/label
                directory.mkdir()
                _, artifacts = ingest_shared(self.video, directory, self.registry, signature, self.root/'cache')
                path = directory/'action-evidence.json'
                self.assertIn(path, artifacts)
                actions.append(path.read_bytes())
                self.assertEqual(read_json(directory/'inference_cache.json')['cache_status'],expected)
            self.assertEqual(run.call_count,1)
        self.assertEqual(*actions)

    def test_unsupported_execution_modes_are_rejected(self):
        devices = ['cuda:'+str(i) for i in range(4)]
        for kind in ['shared','tracking','analytics','independent']:
            check_shared_options(kind)
        check_shared_options('shared', devices)
        for kwargs in [{'kind':'tracking','devices':devices}, {'kind':'shared','half':True},
                       {'kind':'shared','devices':devices[:2]}, {'kind':'shared','pipeline_depth':2}]:
            with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                check_shared_options(**kwargs)

    def test_independent_analytics_writes_flat_evidence_and_full_auxiliary_coverage(self):
        out = self.root/'analytics-only'
        self.write_evidence(out, kind='analytics')
        self.assertFalse((out/'analytics').exists())
        row = json.loads((out/'detections.jsonl').read_text())
        self.assertNotIn('primary_ball', row)
        self.assertEqual(read_json(out/'summary.json')['counts']['ball_detector_frames'],1)
        self.assertIsNotNone(cached_action_evidence(out, self.source))

    def test_editor_opens_generated_actions_after_shared_inference(self):
        from volleymole.run_match import main
        from volleymole.action_evidence import load_action_evidence
        out = self.root/'editor'

        def inference(video, directory, *args):
            self.write_evidence(directory)
            analytics = directory/'analytics/detections.jsonl'
            tracking = directory/'tracking/ball.csv'
            return {'analytics':str(analytics),'tracking':str(tracking)}, [analytics, tracking, directory/'action-evidence.json']

        def build(source, analytics, tracking, pts, directory, *args, **kwargs):
            manifest = directory/'match_manifest.json'
            save_json(manifest, {'source':source,'rallies':[]})
            return read_json(manifest), [manifest]

        def discover(source, directory, args, **kwargs):
            self.assertEqual(args.action_evidence, out/'action-evidence.json')
            actions, signature = load_action_evidence(args, source)
            self.assertEqual(actions['status'], 'complete')
            self.assertIsNotNone(signature)
            return SimpleNamespace(finish=lambda manifest: {'events':[]})

        with patch.dict(os.environ, {'VOLLEYMOLE_API_KEY':'','OPENAI_API_KEY':''}), \
             patch('volleymole.run_match.ModelRegistry', return_value=self.registry), \
             patch('volleymole.run_match.probe', return_value=self.source), \
             patch('volleymole.run_match.inference_signature', return_value={}), \
             patch('volleymole.run_match.ingest_shared', side_effect=inference), \
             patch('volleymole.run_match.build_manifest', side_effect=build), \
             patch('volleymole.event_pipeline.Discovery', side_effect=discover) as discovery, \
             patch('volleymole.event_pipeline.complete_collections') as complete:
            main(['--video',str(self.video),'--models',str(self.bundle),'--output',str(out),
                  '--analysis-mode','events','--llm-config',str(self.root/'disabled.json'),'--no-sound-model'])
        self.assertEqual(discovery.call_count,1)
        self.assertEqual(complete.call_count,1)
        self.assertEqual(read_json(out/'run_config.json')['action_evidence'],str(out/'action-evidence.json'))


if __name__ == '__main__':
    unittest.main()
