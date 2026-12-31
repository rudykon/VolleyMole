"""Reusable narration must preserve reviewed evidence, timing and video packets."""
import contextlib
import copy
import io
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import unittest
from unittest.mock import patch

import numpy as np

from volleymole.common import digest,read_json,save_json
from volleymole.editorial_profiles import narration_settings,performance_direction
from volleymole.narration import prepare,prepare_if_enabled,validate_plan,speech_input,key
from volleymole.narration_audio import fit_sentence,render,write_wav
from volleymole.templates import load_template,main as templates,validate
from volleymole.run_match import argument_parser
from volleymole.meme_audio import RATE,video_signature


class NarrationTests(unittest.TestCase):
    def setUp(self):
        self.temp=tempfile.TemporaryDirectory();self.addCleanup(self.temp.cleanup)
        self.root=Path(self.temp.name);self.video=self.root/'source.mp4'
        self.video.write_bytes(b'placeholder video for planning tests')
        self.report={'output':str(self.video),'expected_duration_sec':10.,
            'clips':[{'rank':1,'source_start_sec':0.,'source_end_sec':4.}],
            'segments':[
                {'index':0,'kind':'teaser','rank':1,'timeline_start_sec':0.,'timeline_end_sec':1.},
                {'index':1,'kind':'transition','next_rank':1,'timeline_start_sec':1.,'timeline_end_sec':4.},
                {'index':2,'kind':'rally','rank':1,'timeline_start_sec':4.,'timeline_end_sec':8.,'source_start_sec':0.},
                {'index':3,'kind':'replay','rank':1,'timeline_start_sec':8.,'timeline_end_sec':10.,'peak_sec':2.},
            ]}
        save_json(self.root/'render_report_lively.json',self.report)
        save_json(self.root/'edit_decision.json',{'collection':'highlights','selected':[
            {'rank':1,'rally_id':'r1','title':'追到边线','reason':'球员追到边线，将球垫回场内。'}]})
        self.template=load_template('sumi')
        save_json(self.root/'run_config.json',{'style':'lively','design_suite':'sumi','quality':'1080p','template':self.template})

    def reviewed(self):
        path=prepare(self.root)
        plan=read_json(path)
        plan['cues']=[c for c in plan['cues'] if c['phase']=='action']
        plan['cues'][0].update(text='追出去！还真救回来了！',reviewed=True,direction='先紧张，再惊喜。')
        save_json(path,plan)
        return path,plan

    def test_templates_roundtrip_creative_sections_and_cli_override(self):
        target=self.root/'template.json'
        with contextlib.redirect_stdout(io.StringIO()):
            templates(['export','--from-run',str(self.root),'--output',str(target)])
        saved=load_template(target)
        for section in ('typography','narration','audio'):self.assertEqual(saved[section],self.template[section])
        args=argument_parser().parse_args(['--video','sample.mp4','--template',str(target),'--quality','720p'])
        self.assertEqual(args.template_snapshot['narration']['profile'],'passionate_humorous')
        self.assertEqual(args.quality,'720p')
        args=argument_parser().parse_args(['--video','sample.mp4','--template',str(target),'--design-suite','atelier'])
        self.assertNotIn('typography',args.template_snapshot)
        self.assertIn('narration',args.template_snapshot)

    def test_invalid_policy_and_hidden_paths_are_rejected(self):
        for change in ({'narration':{'max_tempo':2}}, {'narration':{'api_key':'x'}},
                       {'narration':{'delivery':'unknown'}}, {'narration':{'speaker':'unknown'}},
                       {'narration':{'duck_db':float('nan')}}, {'narration':{'enabled':'yes'}},
                       {'narration':[]},
                       {'typography':{'profile':'sumi_brush_kai','font_path':'/tmp/font'}}):
            with self.subTest(change=change),self.assertRaises(ValueError):validate({**self.template,**change})

    def test_prepare_uses_real_timeline_and_never_overwrites_edited_copy(self):
        path=prepare_if_enabled(self.root);plan=read_json(path)
        self.assertEqual([c['phase'] for c in plan['cues']],['intro','title','action','replay'])
        self.assertTrue(all(c['text']=='' and c['reviewed'] is False for c in plan['cues']))
        self.assertIn('先写事实',path.with_name('文案与配音要求.md').read_text())
        path,plan=self.reviewed();before=path.read_bytes()
        self.assertEqual(prepare(self.root),path);self.assertEqual(path.read_bytes(),before)
        changed=copy.deepcopy(self.report);changed['expected_duration_sec']=11.
        save_json(self.root/'render_report_lively.json',changed)
        self.assertNotEqual(prepare(self.root),path)
        self.assertEqual(path.read_bytes(),before)

    def test_performance_changes_by_phase_and_collection(self):
        self.assertIn('惊喜',performance_direction('highlights','action'))
        self.assertIn('包袱前停半拍',performance_direction('bloopers','replay'))
        self.assertNotEqual(performance_direction('highlights','setup'),performance_direction('highlights','action'))

    def test_fast_delivery_and_voice_are_independent_and_old_plans_still_match(self):
        path,plan=self.reviewed()
        cue=plan['cues'][0]
        request=speech_input(plan,cue)
        self.assertEqual(request['speaker'],'Vivian')
        self.assertIn('语速快',request['instruct'])
        self.assertIn('拔高音调',request['instruct'])
        self.assertIn(cue['direction'],request['instruct'])
        self.assertNotIn('语速适中',request['instruct'])
        plan['settings']['speaker']='Eric'
        self.assertEqual(speech_input(plan,cue),{**request,'speaker':'Eric'})
        plan['settings'].update(speaker='Dylan',delivery='standard')
        original=speech_input(plan,cue)
        self.assertIn('语速适中',original['instruct'])
        self.assertNotEqual(key(original),key(request))
        del plan['settings']['delivery']
        save_json(path,plan)
        self.assertEqual(speech_input(validate_plan(path),cue),original)
        self.assertEqual(narration_settings()['delivery'],'courtside')

    def test_side_out_intro_and_funny_delivery(self):
        doc=load_template('side-out')
        self.assertTrue(doc['narration']['enabled'])
        self.assertEqual(doc['narration']['speaker'],'Vivian')
        self.report['segments'][0]={'kind':'intro','index':0,'timeline_start_sec':0.,'timeline_end_sec':1.}
        save_json(self.root/'render_report_lively.json',self.report)
        decision=read_json(self.root/'edit_decision.json')
        save_json(self.root/'edit_decision.json',{**decision,'collection':'bloopers'})
        save_json(self.root/'run_config.json',{'style':'lively','template':doc})
        path=prepare_if_enabled(self.root)
        plan=read_json(path)
        for cue in plan['cues']:cue.update(text='人呢？',reviewed=True)
        save_json(path,plan)
        self.assertEqual(validate_plan(path)['cues'][0]['phase'],'intro')
        self.assertIn('包袱前停半拍',speech_input(plan,plan['cues'][2])['instruct'])
        plan['cues'][0]['segment_indexes']=[0,1]
        save_json(path,plan)
        with self.assertRaisesRegex(ValueError,'片段类型'):validate_plan(path)

    @unittest.skipUnless(shutil.which('ffmpeg'),'FFmpeg required')
    def test_speed_is_capped_once_and_preserves_pitch(self):
        tone=.1*np.sin(np.arange(RATE*2)*2*np.pi*240/RATE)
        sound=np.repeat(tone[:,None],2,axis=1).astype(np.float32)
        for limit,expected in ((1.,1.),(1.03,1.03),(1.08,1.07)):
            fitted,stats=fit_sentence(sound,2.5,limit,preferred_tempo=1.07)
            self.assertAlmostEqual(stats['tempo_factor'],expected)
            self.assertAlmostEqual(len(fitted)/RATE,2./expected,delta=.03)
            peak=np.argmax(np.abs(np.fft.rfft(fitted[:,0])))*RATE/len(fitted)
            self.assertAlmostEqual(peak,240,delta=1)
        _,stats=fit_sentence(sound,1.9,1.08,preferred_tempo=1.07)
        self.assertAlmostEqual(stats['tempo_factor'],2/1.86)

    def test_shorten_internal_silence_preserves_speech_and_comic_beat(self):
        word=np.full((RATE//4,2),.1,dtype=np.float32)
        gap=np.zeros((RATE//2,2),dtype=np.float32)
        original=np.concatenate([word,gap,-word])
        for pause,removed in ((None,0),(.14,.36),(.26,.24)):
            fitted,stats=fit_sentence(original,2.,1.08,pause_sec=pause)
            self.assertAlmostEqual(stats['pause_reduction_sec'],removed)
            self.assertEqual(len(fitted),round((1-removed)*RATE))
            self.assertTrue(np.all(fitted[500:len(word)]==word[500:]))
            self.assertTrue(np.all(fitted[-len(word):-500]==-word[:-500]))
        # A quiet syllable on only one channel must not be mistaken for silence.
        original[len(word):-len(word),1]=.002
        fitted,stats=fit_sentence(original,2.,1.08,pause_sec=.14)
        self.assertEqual(stats['pause_reduction_sec'],0)
        self.assertEqual(len(fitted),len(original))

    def test_draft_stale_video_and_tampered_evidence_fail_before_synthesis(self):
        path=prepare(self.root)
        with self.assertRaisesRegex(ValueError,'尚未逐句核对'):validate_plan(path)
        path,plan=self.reviewed();self.assertEqual(len(validate_plan(path)['cues']),1)
        tampered=copy.deepcopy(plan);tampered['cues'][0]['evidence']['reason']='已确认得分'
        save_json(path,tampered)
        with self.assertRaisesRegex(ValueError,'事实依据'):validate_plan(path)
        save_json(path,plan);self.video.write_bytes(b'different edit')
        with self.assertRaisesRegex(ValueError,'source 已变化'):validate_plan(path)

    def test_segment_windows_unsafe_ids_and_overlap_are_rejected(self):
        path,plan=self.reviewed()
        for change in ({'id':'../escape'},{'window_end_sec':9.},{'segment_indexes':[2,3]},
                       {'preferred_start_sec':float('nan')},{'rank':2}):
            bad=copy.deepcopy(plan);bad['cues'][0].update(change)
            # Simulate an externally edited non-standard JSON containing NaN.
            path.write_text(json.dumps(bad,ensure_ascii=False))
            with self.subTest(change=change),self.assertRaises(ValueError):validate_plan(path)
        bad=copy.deepcopy(plan);bad['cues'].append({**bad['cues'][0],'id':'duplicate-window'})
        save_json(path,bad)
        with self.assertRaisesRegex(ValueError,'窗口重叠'):validate_plan(path)

    def test_long_speech_is_rejected_instead_of_cut_or_high_speed(self):
        sound=np.full((RATE*3,2),.1,dtype=np.float32)
        with self.assertRaisesRegex(ValueError,'缩短文案'):fit_sentence(sound,1.,1.08)

    @unittest.skipUnless(shutil.which('ffmpeg') and shutil.which('ffprobe'),'FFmpeg required')
    def test_real_mux_keeps_video_packets_and_rejects_stale_speech(self):
        subprocess.run(['ffmpeg','-v','error','-y','-f','lavfi','-i','color=c=white:s=64x112:r=30',
            '-f','lavfi','-i','anullsrc=r=48000:cl=stereo','-t','10','-c:v','libx264','-threads','2',
            '-pix_fmt','yuv420p','-c:a','aac',str(self.video)],check=True)
        path,plan=self.reviewed();cue=plan['cues'][0]
        raw=path.parent/'raw';raw.mkdir()
        sound=np.repeat((np.sin(np.arange(RATE)*2*np.pi*240/RATE)*.1)[:,None],2,axis=1).astype(np.float32)
        asset=raw/(cue['id']+'.wav');write_wav(asset,sound)
        save_json(asset.with_suffix('.json'),{'input_key':key(speech_input(plan,cue)),'audio_sha256':digest(asset)})
        target=self.root/'outputs/narrated.mp4'
        render(path,target)
        self.assertEqual(video_signature(self.video),video_signature(target))
        report=read_json(target.with_suffix('.narration.json'))
        self.assertTrue(report['video_and_timestamps_unchanged'])
        self.assertFalse(report['sentence_truncation'])
        self.assertAlmostEqual(report['cues'][0]['tempo_factor'],1.07)
        self.assertLess(report['true_peak_dbfs'],0)
        self.assertIn('追出去',target.with_suffix('.srt').read_text())
        plan['cues'][0]['direction']='新的语气';save_json(path,plan)
        with self.assertRaisesRegex(ValueError,'重新合成'):render(path,self.root/'other.mp4')


if __name__=='__main__':unittest.main()
