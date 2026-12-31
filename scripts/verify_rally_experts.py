#!/usr/bin/env python3
"""Paired native equivalence replay of the lossless patch experts on earlier evaluation evidence."""
from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import sys

import av
import cv2
import numpy as np
import torch
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from volleymole.action_spotting import LocalActionSpotter, dense_probabilities, file_hash, proposals
from volleymole.rally_experts import MODEL_ID, STATE_LABELS, RallyExperts
from volleymole.models import ModelRegistry
from volleymole.model_catalog import original_model_directory
from volleymole.state_model import StateClassifier, uniform_indices
import train_action_spotter as spotting


def sources(state):
    result = {}
    for path in (ROOT/'runs').glob('20*-reviewed/analysis/parts/set-*/match_manifest.json'):
        data = json.loads(path.read_text())['source']
        result[data['path']] = data
    for r in json.loads((state/'blind-windows.json').read_text()):
        result[r['src']['path']] = r['src']
    return result


def home_frames(source, midpoint):
    midpoint += source.get('start_sec',0.)
    frames = []
    with av.open(source['path']) as container:
        stream = container.streams.video[0]
        stream.codec_context.thread_count = 2
        container.seek(max(0,int((midpoint-.5)/float(stream.time_base))),stream=stream)
        for frame in container.decode(stream):
            at = float(frame.pts*stream.time_base)
            if at < midpoint-.5:
                continue
            if at > midpoint+.5:
                break
            image = frame.to_ndarray(format='bgr24')
            if source.get('rotation'):
                image = cv2.rotate(image,{90:cv2.ROTATE_90_COUNTERCLOCKWISE,180:cv2.ROTATE_180,
                                          270:cv2.ROTATE_90_CLOCKWISE}[source['rotation']])
            frames.append(image)
    if not frames:
        raise ValueError('No source frames at archived state window')
    return frames


def classification_metrics(predicted, truth):
    cm = np.bincount(3*np.asarray(truth)+np.asarray(predicted),minlength=9).reshape(3,3)
    f1 = 2*cm.diagonal()/np.maximum(1,cm.sum(0)+cm.sum(1))
    return {'n':len(truth),'accuracy':float(np.mean(np.asarray(truth)==np.asarray(predicted))),
            'macro_f1':float(np.mean(f1[cm.sum(1)>0])),'confusion_true_rows':cm.tolist()}


@torch.inference_mode()
def verify_states(model, device, checkpoint, state, public_manifest):
    dtype = torch.float16 if torch.device(device).type=='cuda' else torch.float32
    teacher = VideoMAEForVideoClassification.from_pretrained(checkpoint,local_files_only=True,dtype=dtype).to(device).eval()
    processor = VideoMAEImageProcessor.from_pretrained(checkpoint,local_files_only=True)
    current_logits = []
    hook = model.state_expert.register_forward_hook(lambda module, args, out: current_logits.append(out.logits.detach().cpu()))
    public = {row['video']:row for row in json.loads(public_manifest.read_text())['samples']}
    home = sources(state)
    result,details = {},{}
    for key in ('public-test','old','fresh_uniform','fresh_serve'):
        data = torch.load(state/(key+'.pt'),weights_only=True)
        predicted = []
        old = []
        max_delta = 0.
        max_logit_delta = 0.
        for row in data['meta']:
            if row['domain']=='public':
                source_dir = public_manifest.parent/public[row['clip']]['frame_directory']
                frames = [cv2.imread(str(source_dir/f'{i:06d}.jpg')) for i in range(row['center']-12,row['center']+13)]
            else:
                frames = home_frames(home[row['clip']],row['mid'])
            evidence = model.classify(frames)
            images = [cv2.resize(cv2.cvtColor(frames[i],cv2.COLOR_BGR2RGB),(224,224)) for i in uniform_indices(len(frames))]
            inputs = processor(images,return_tensors='pt')['pixel_values'].to(device,dtype=dtype)
            logits = teacher(pixel_values=inputs).logits
            max_logit_delta = max(max_logit_delta, float((logits.cpu()-current_logits.pop()).abs().max()))
            probs = logits.softmax(-1)[0].float().cpu().numpy()
            candidate = np.asarray([evidence.probabilities[c] for c in STATE_LABELS],dtype=np.float32)
            max_delta = max(max_delta,float(np.max(np.abs(probs-candidate))))
            predicted.append(int(candidate.argmax()));old.append(int(probs.argmax()))
        result[key] = classification_metrics(predicted,data['y'].numpy())
        details[key] = {'paired_labels_equal':predicted==old,'max_abs_probability_difference':max_delta,
                        'max_abs_raw_logit_difference':max_logit_delta,
                        'baseline':classification_metrics(old,data['y'].numpy()),'source_sha256':file_hash(state/(key+'.pt'))}
        if max_delta != 0. or max_logit_delta != 0. or predicted!=old:
            raise ValueError(f'State expert probabilities differ on {key}')
        if key=='fresh_uniform':
            for date in ('20261117','20261124'):
                ix = [i for i,row in enumerate(data['meta']) if row['group']==date]
                result[date] = classification_metrics(np.asarray(predicted)[ix],data['y'].numpy()[ix])
        print('state',key,len(predicted),max_delta,flush=True)
    hook.remove()
    return result,details


@torch.inference_mode()
def verify_spotting(model, teacher, path, old_report):
    split = spotting.load_split(path,'test')
    reference = json.loads(old_report.read_text())
    if reference['manifest_sha256'] != split['manifest_sha256']:
        raise ValueError('Historical test evidence changed')
    total = proposals_count = 0
    rows, all_scores = [],[]
    historical_predictions = {r['video']:r['events'] for r in reference['predictions']}
    maximum = {'features':0., 'head_logits':0., 'probabilities':0., 'historical_event_scores':0.}
    for s in split['samples']:
        frames = sorted((path.parent/s['frame_directory']).glob('*.jpg'))
        digest = hashlib.sha256()
        new_x,old_x = [],[]
        for start in range(0,len(frames),64):
            images = []
            for frame in frames[start:start+64]:
                digest.update(f'{frame.name} {file_hash(frame)}\n'.encode())
                images.append(cv2.imread(str(frame)))
            new_x.append(model.encode_event_frames(images));old_x.append(teacher.backbone.encode(images))
        if digest.hexdigest()!=s['source_frame_hash_manifest_sha256'] or len(frames)!=s['frames']:
            raise ValueError('Source JPEG identity or coverage changed')
        x = np.concatenate(new_x);base_x=np.concatenate(old_x)
        maximum['features'] = max(maximum['features'],float(np.max(np.abs(x-base_x))))
        # Inspect actual pre-sigmoid recurrent logits at the reference overlap boundaries.
        for start in range(0,len(x),teacher.config['stride']):
            end = min(len(x),start+teacher.config['window'])
            values = torch.as_tensor(x[start:end],device=next(model.event_head.parameters()).device)[None]
            ref_values = torch.as_tensor(base_x[start:end],device=next(teacher.head.parameters()).device)[None]
            maximum['head_logits'] = max(maximum['head_logits'],float((model.event_head(values)-teacher.head(ref_values)).abs().max()))
            if end==len(x):
                break
        scores = model.action_probabilities(x)
        native = dense_probabilities(teacher.head,base_x,teacher.config['window'],teacher.config['stride'])
        maximum['probabilities'] = max(maximum['probabilities'],float(np.max(np.abs(native-scores))))
        times = np.arange(len(scores))/s['fps']
        events = proposals(scores,times,.5,model.inference['nms_sec'])
        expected = proposals(native,times,teacher.config['threshold'],teacher.config['nms_sec'])
        if events != expected:
            raise ValueError('Native proposals differ')
        archived = historical_predictions[s['video']]
        if [(e['label'],e['frame_index']) for e in events] != [(e['label'],e['frame_index']) for e in archived]:
            raise ValueError('Historical event identities differ')
        for lhs,rhs in zip(events,archived):
            maximum['historical_event_scores'] = max(maximum['historical_event_scores'],abs(lhs['raw_probability']-rhs['raw_probability']))
        rows.append({'sample':s,'truth':[{'label':e['label'],'time_sec':e['frame']/s['fps']} for e in s['annotation_row']['events']]})
        all_scores.append(scores);proposals_count+=len(events);total+=len(scores)
    if any(v!=0 for k,v in maximum.items() if k!='historical_event_scores'):
        raise ValueError(f'Native expert features, logits or probabilities differ: {maximum}')
    metrics = {str(t):spotting.score_rows(rows,all_scores,.5,model.inference['nms_sec'],t)[0] for t in (.2,.5,1.)}
    if metrics != reference['metrics']:
        raise ValueError('Official test counts differ')
    return {**metrics,'n_clips':len(rows),'frames':total,'manifest_sha256':split['manifest_sha256'],'max_abs_differences':maximum,
            'original_proposals_equal':True,'proposals':proposals_count,'historical_metrics_equal':True}


@torch.inference_mode()
def verify_portability(checkpoint, device, public_manifest):
    bundle = ROOT / 'runs/optimize-models/bundle'
    registry = ModelRegistry(bundle, bundle / 'model_manifest.json')
    state = StateClassifier(registry, device)
    temporal = ROOT / 'runs/optimize-models/temporal/spotter.pt'
    events = LocalActionSpotter(temporal, original_model_directory(ROOT) / 'actions/resnet18-f37072fd.pth', device)
    model = RallyExperts.from_checkpoint(checkpoint, device)
    sample = json.loads(public_manifest.read_text())['samples'][0]
    frame_paths = sorted((public_manifest.parent / sample['frame_directory']).glob('*.jpg'))[:25]
    real = [cv2.imread(str(path)) for path in frame_paths]
    rng = np.random.default_rng(20261201)
    synthetic = [rng.integers(0, 256, (137, 239, 3), dtype=np.uint8) for _ in range(16)]
    result = {}
    for name, frames in [('synthetic', synthetic), ('VNL', real)]:
        candidate_state = model.classify(frames)
        original_state = state.classify(frames)
        if candidate_state != original_state:
            raise RuntimeError(f'Native state adapter mismatch on {name} on {device}')
        candidate_x = model.encode_event_frames(frames)
        original_x = events.backbone.encode(frames)
        candidate_p = model.action_probabilities(candidate_x)
        original_p = dense_probabilities(events.head, original_x, events.config['window'], events.config['stride'])
        times = np.arange(len(frames)) / events.config['fps']
        keep = ('label', 'frame_index', 'time_sec', 'source_time_sec', 'raw_probability')
        candidate_rows = [{k: r[k] for k in keep} for r in model.spot_dense_features(candidate_x, times)]
        original_rows = [{k: r[k] for k in keep} for r in events.predict_frames(frames, times)]
        if not np.array_equal(candidate_x, original_x) or not np.array_equal(candidate_p, original_p) or candidate_rows != original_rows:
            raise RuntimeError(f'Native spotting adapter mismatch on {name} on {device}')
        result[name] = {'frames': len(frames), 'identical_state_evidence': True, 'state_probabilities': candidate_state.probabilities,
                        'event_feature_values_compared': candidate_x.size, 'dense_probabilities_compared': candidate_p.size,
                        'identical_event_proposals': len(candidate_rows), 'max_abs_difference': 0.,
                        'visual_input_sha256': hashlib.sha256(b''.join(frame.tobytes() for frame in frames)).hexdigest()}
    return {'checkpoint_sha256': model.sha256, 'device': device, 'state_dtype': str(state.dtype),
            'event_encoder_compute_policy': events.backbone.compute_policy, 'samples': result,
            'public_video': sample['video'], 'test_labels_used_for_training_or_selection': False}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--portability-only', action='store_true', help='Compare the production adapters on synthetic and recorded source windows.')
    args=parser.parse_args()
    cv2.setNumThreads(1);torch.set_num_threads(2)
    opt = ROOT/'runs/optimize-models'; work=ROOT/'runs/consolidate-models/temporal'; state=opt/'state'; manifest=opt/'temporal/new-test/manifest.json'
    if args.portability_only:
        report = verify_portability(args.checkpoint, args.device, manifest)
        spotting.save_json(args.output, report)
        print(json.dumps(report, indent=2))
        return
    model=RallyExperts.from_checkpoint(args.checkpoint,args.device)
    teacher=LocalActionSpotter(opt/'temporal/spotter.pt',original_model_directory(ROOT)/'actions/resnet18-f37072fd.pth',args.device)
    result,paired=verify_states(model,args.device,state/'model',state,manifest)
    scopes=[('old',ROOT/'data/public_benchmarks/volleyball/vnl_stes/prepared/test_final_sealed/manifest.json',opt/'temporal/prior-benchmark.json'),
            ('fresh',manifest,opt/'temporal/fresh-candidate.json'),('unseen',work/'unseen-test/manifest.json',work/'unseen-test/teacher.json'),
            ('confirmation',work/'confirmation-test/manifest.json',work/'confirmation-test/teacher.json')]
    action={}
    for tag,path,report in scopes:
        action[tag]=verify_spotting(model,teacher,path,report)
        print('spotting',tag,action[tag]['frames'],action[tag]['max_abs_differences'],flush=True)
    spotting.save_json(args.output,{'model_id':MODEL_ID,'checkpoint_sha256':model.sha256,'test_labels_used_for_training_or_selection':False,
        'evaluation_kind':'native equivalence replay of previously opened data','device':args.device,'state':result,
        'state_paired_against_runtime_original':paired,'spotting':action})


if __name__=='__main__':
    main()
