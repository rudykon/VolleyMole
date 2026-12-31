"""Shared court, rally, crowd and narration inference for the four-model bundle."""
import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
import csv
from fractions import Fraction
import json
import os
from pathlib import Path
import shutil
import tempfile

import numpy as np

from .common import ROOT, digest, identity, probe, read_json, save_json
from .video import chunks, decode


def checked_model(bundle, manifest, role):
    from .consolidated_models import verify_model
    return Path(verify_model(bundle, manifest['models'][role])['path'])


def check_shared_options(kind, devices=None, pipeline_depth=1, auxiliary_device=None, vball_engine='ort', half=False):
    if kind not in ('shared', 'analytics', 'tracking', 'independent'):
        raise ValueError('未知四模型推理模式')
    if devices:
        from .gpu_stages import parse_devices
        parse_devices(devices)
        if kind != 'shared':
            raise ValueError('四模型的 --devices 需要 shared 模式和四个不同的 CUDA 设备')
    if pipeline_depth != 1 or auxiliary_device or vball_engine != 'ort':
        raise ValueError('四模型按共享任务头调度，支持默认 --pipeline-depth、--vball-engine 和辅助设备设置')
    if half:
        raise ValueError('四模型包按各模型的已验证精度运行，请省略 --half')


BALL_FIELDS = ('Frame','Visibility','X','Y','Radius','Confidence','SourceTime','evidence')


def attach_clock(track, frame, clock):
    return dict(track, Frame=frame, SourceTime=clock['source_time_s'],
                evidence='vball_heatmap_detection' if track['Visibility'] else 'vball_not_detected')


def write_editor_evidence(output, spool, source, windows, events, clock, manifest, bundle, partial, regular,
                          kind='shared', placement=None, event_encoder_batches=0, event_encoder_frames=0):
    from .action_evidence import validate_action_evidence
    shared = kind == 'shared'
    analytics_dir = output/'analytics' if shared else output
    analytics_dir.mkdir(parents=True, exist_ok=True)
    if shared:
        (output/'tracking').mkdir(parents=True, exist_ok=True)
    spool.seek(0)
    counts={'not_run_vball_visible':0,'not_run_action_ball_available':0,'ran_vball_missing':0}
    with ExitStack() as stack:
        detections = stack.enter_context((analytics_dir/'detections.jsonl').open('w'))
        if shared:
            balls = stack.enter_context((output/'tracking/ball.csv').open('w'))
            pts = stack.enter_context((output/'tracking/source_pts.csv').open('w'))
            writer = csv.DictWriter(balls, fieldnames=BALL_FIELDS)
            writer.writeheader()
        for i, line in enumerate(spool):
            observation = json.loads(line)
            state = windows[i//30]
            raw = observation['actions']
            row = dict(clock[i], state=state['state'], state_confidence=max(state['probabilities'].values()),
                       state_probabilities=state['probabilities'])
            actions = [item for item in raw if item['class'] not in ('ball','serve')]
            if shared:
                track = attach_clock(observation['track'], i, clock[i])
                writer.writerow(track)
                pts.write(f"{track['SourceTime']:.9f}\n")
                if track['Visibility']:
                    status, origin, boxes = 'not_run_vball_visible', None, []
                else:
                    boxes = [a for a in raw if a['class'] == 'ball' and a['confidence'] >= .25]
                    if boxes:
                        status, origin = 'not_run_action_ball_available', 'action_detector'
                    else:
                        status, origin, boxes = 'ran_vball_missing', 'auxiliary_ball_detector', observation['auxiliary']
                counts[status] += 1
                box = max(boxes, key=lambda item:item['confidence'], default=None)
                row.update(primary_ball=track, ball=dict(box,origin=origin) if box else None,
                           raw_balls=observation['auxiliary'] if status == 'ran_vball_missing' else [],
                           raw_actions=raw, actions=actions, players=observation['players'], auxiliary_ball_status=status)
            else:
                boxes = observation['auxiliary']
                row.update(ball=max(boxes,key=lambda item:item['confidence'],default=None),actions=actions,
                           players=observation['players'],raw_actions=raw,raw_balls=boxes)
            detections.write(json.dumps(row, allow_nan=False)+'\n')
    source=dict(source,identity=identity(source['path']))
    if shared:
        save_json(output/'match_manifest.json',{'source':source})
    manifest_hash=digest(bundle/'manifest.json')
    origin={'mode':'consolidated_shared_models','manifest_sha256':manifest_hash,
            'source':source['identity'],'parameters':{'max_frames':len(clock) if partial else None},
            'models':{k:v['model_id'] for k,v in manifest['models'].items()}}
    native_windows=[dict(start_frame=w['first_frame'],end_frame=w['last_frame'],
                         start_s=clock[w['first_frame']]['time_s'],end_s=clock[w['last_frame']]['time_s'],
                         state=w['state'],confidence=max(w['probabilities'].values()),probabilities=w['probabilities'],
                         sampled_frames=w['sampled_frames']) for w in windows]
    summary = {'status':'partial_smoke' if partial else 'complete', 'input':source['path'],
               'processed_frames':len(clock),'state_windows':native_windows,
               'counts':{'decoded_frames':len(clock),'decode_passes':1}}
    summary['counts'].update(state_calls=len(windows), action_frames=len(clock), person_frames=len(clock),
                             event_encoder_batches=event_encoder_batches, event_encoder_frames=event_encoder_frames,
                             timed_action_sequences=int(regular))
    if shared:
        summary['ball_scheduling'] = counts
        summary['counts'].update(vball_calls=(len(clock)+8)//9, vball_frames=len(clock),
                                 ball_detector_frames=counts['ran_vball_missing'])
    else:
        summary['counts']['ball_detector_frames'] = len(clock)
    if placement:
        summary['device_assignment'] = placement
    save_json(output/'summary.json', summary)
    model=manifest['models']['rally_sequence']
    action={'schema_version':1,'source':{'sha256':source['identity']['sha256'],'duration_sec':source['duration_sec'],
            'time_basis':'source_relative_to_container_start'},'model':{'model_id':model['model_id'],
            'sha256':model['files'][model['primary']]['sha256'],'manifest_sha256':manifest_hash},
            'events':events,'status':'unsupported' if not regular else 'partial' if partial else 'complete',
            'covered_start_sec':clock[0]['time_s'] if regular else None,
            'covered_end_sec':min(source['duration_sec'],clock[-1]['time_s']+.04) if regular else None,
            'processed_frames':len(clock),'finalized_frames':len(clock) if regular else 0}
    save_json(output/'action-evidence.json',validate_action_evidence(action,source))
    if not shared:
        return
    for kind, files in (('analytics', ('detections.jsonl',)), ('tracking', ('ball.csv', 'source_pts.csv'))):
        directory = output/kind
        save_json(directory/'summary.json', summary)
        hashes = {name:digest(directory/name) for name in (*files, 'summary.json')}
        save_json(directory/'provenance.json', dict(origin, artifact_sha256=hashes,
                  action_evidence_sha256=digest(output/'action-evidence.json')))


def load_court(manifest, spatial_path, device):
    from .court_perception import CourtPerception
    spatial_id = manifest['models']['court_perception']['model_id']
    if spatial_id == 'court-perception-yolo26x-class-experts':
        from .court_class_experts import ClassRoutedCourt
        court = ClassRoutedCourt.from_checkpoint(spatial_path, device)
    elif spatial_id == 'court-perception-yolo26x-routed':
        from .court_perception_routed import RoutedCourtPerception
        court = RoutedCourtPerception.from_checkpoint(spatial_path, device)
    elif spatial_id == 'court-perception-yolo26x-multitask':
        court = CourtPerception.from_checkpoint(spatial_path, device)
    else:
        raise ValueError(f'Unsupported court architecture: {spatial_id}')
    return court


def track_only(args, manifest, output, verified):
    court = load_court(manifest, Path(verified['court_perception']['path']), args.device)
    calls = frames = 0
    with (output/'ball.csv').open('w') as balls, (output/'source_pts.csv').open('w') as pts:
        writer = csv.DictWriter(balls, fieldnames=BALL_FIELDS)
        writer.writeheader()
        for batch in chunks(decode(args.video, max_frames=args.max_frames), 9):
            tracks = court.track_frames([packet.pixels for packet in batch])
            for packet, track in zip(batch, tracks, strict=True):
                writer.writerow(attach_clock(track, packet.index, packet.clock()))
                pts.write(f"{packet.source_sec:.9f}\n")
            calls += 1
            frames += len(batch)
    save_json(output/'summary.json', {'status':'partial_smoke' if args.max_frames is not None else 'complete',
              'input':str(args.video),'processed_frames':frames,'backend':{'device':args.device,'engine':'pytorch'},
              'counts':{'decode_passes':1,'decoded_frames':frames,'vball_calls':calls}})


def analyze(args, manifest, output, verified=None):
    from .rally_sequence import RallySequence
    kind = getattr(args, 'kind', 'shared')
    devices = getattr(args, 'devices', None)
    paths = {role:Path(verified[role]['path']) if verified is not None else checked_model(args.bundle,manifest,role)
             for role in ('court_perception','rally_sequence')}
    if devices and manifest['models']['rally_sequence']['model_id'] != 'rally-state-action-videomae-resnet18-bigru-shared-patch-experts':
        raise ValueError('四卡时序专家调度需要正式发布的 shared-patch-experts 四模型包；本实验包支持 --device')
    court = load_court(manifest, paths['court_perception'], devices[2] if devices else args.device)
    temporal_path = paths['rally_sequence']
    temporal_id = manifest['models']['rally_sequence']['model_id']
    fused = temporal_id == 'rally-sequence-videomae-court-bigru'
    patch_experts = temporal_id == 'rally-state-action-videomae-resnet18-bigru-shared-patch-experts'
    if patch_experts:
        import cv2
        from .rally_experts import RallyExperts
        sequence = RallyExperts.from_checkpoint(temporal_path, args.device)
    elif fused:
        from .court_conditioned_sequence import CourtConditionedSequence
        from .court_temporal_features import encode_court_motion
        sequence=CourtConditionedSequence.from_checkpoint(temporal_path,args.device)
    elif temporal_id == 'rally-sequence-videomae-base-bigru-multitask':
        sequence = RallySequence.from_checkpoint(temporal_path, args.device)
    else:
        raise ValueError(f'Unsupported rally architecture: {temporal_id}')
    placement = None
    if devices:
        court.place_tracking(devices[3])
        sequence.event_encoder.to(devices[1])
        sequence.event_head.to(devices[1])
        placement = {key:str(next(module.parameters()).device) for key,module in (
            ('state',sequence.state_expert),('event_encoder',sequence.event_encoder),('event_head',sequence.event_head),
            ('court_pyramid',court.pose),('action_boxes',court.action),('auxiliary_ball',court.auxiliary),
            ('ball_tracking',court.tracking))}
        if set(placement.values()) != set(devices):
            raise RuntimeError(f'四模型任务设备分配失败 {placement}')
    source = probe(args.video)
    clocks, windows = [], []
    state_pending = spot_pending = None
    features_shape = None
    event_encoder_batches = event_encoder_frames = 0
    try:
        source_rate = all(Fraction(source[key]) == 25 for key in ('nominal_fps', 'average_fps'))
    except (ValueError, ZeroDivisionError):
        source_rate = False
    with tempfile.TemporaryFile(dir=output) as cache, tempfile.TemporaryFile(dir=output) as motion_cache, \
         tempfile.TemporaryFile(mode='w+t',dir=output) as out, ExitStack() as stack:
        pool = stack.enter_context(ThreadPoolExecutor(max_workers=2)) if devices else None
        pending_features = None
        def store_features(values, expected):
            nonlocal features_shape, event_encoder_batches, event_encoder_frames
            values = np.asarray(values, dtype=np.float16)
            if values.ndim != 2 or len(values) != expected:
                raise ValueError('Missing dense action features')
            features_shape = values.shape[1]
            values.tofile(cache)
            event_encoder_batches += 1
            event_encoder_frames += len(values)

        def consume(flush=False):
            nonlocal state_pending, spot_pending, pending_features
            while len(state_pending) >= 30 or (flush and len(state_pending)):
                part, state_pending = state_pending[:30], state_pending[30:]
                state = sequence.classify_features(part)
                start = windows[-1]['last_frame'] + 1 if windows else 0
                windows.append({'first_frame': start, 'last_frame': start + len(part) - 1,
                                'sampled_frames': [start + i for i in state.sampled_indices],
                                'state': state.label, 'probabilities': state.probabilities})
            # Use the reference's 64-frame encoder batches, independently of
            # the court model's 9-frame inputs and 30-frame state windows.
            while source_rate and (len(spot_pending) >= 64 or (flush and len(spot_pending))):
                part, spot_pending = spot_pending[:64], spot_pending[64:]
                extractor = sequence.encode_event_frames if patch_experts else sequence.dense_features
                if pool:
                    if pending_features:
                        future, count = pending_features
                        store_features(future.result(), count)
                    pending_features = pool.submit(extractor, part),len(part)
                else:
                    store_features(extractor(part),len(part))

        packets = decode(args.video, max_frames=args.max_frames)
        if getattr(args, 'event_frame_cache', None):
            from .event_frames import tap
            packets = tap(packets, args.event_frame_cache, args.event_frame_fps)
        for batch in chunks(packets, 9):
            frames = [packet.pixels for packet in batch]
            detection = court.predict if kind == 'shared' else court.detections
            pending_court = pool.submit(detection, frames) if pool else None
            if fused and source_rate:
                encode_court_motion(court,frames).tofile(motion_cache)
            encoded = sequence.encode(frames)
            state_pending = encoded if state_pending is None else np.concatenate((state_pending, encoded))
            if source_rate:
                # The ResNet18 expert sees the original aspect-ratio transform
                # of the eight-model exporter. Resizing state thumbnails loses detail.
                spot_images = np.stack([cv2.resize(frame, (398, 224)) for frame in frames]) if patch_experts else encoded
                spot_pending = spot_images if spot_pending is None else np.concatenate((spot_pending, spot_images))
            consume()
            observations = pending_court.result() if pool else detection(frames)
            for packet, observation in zip(batch, observations, strict=True):
                clocks.append(packet.clock())
                out.write(json.dumps(observation, allow_nan=False) + '\n')
        count = len(clocks)
        if not count:
            raise ValueError('Source produced no video frames')
        consume(flush=True)
        if pending_features:
            future, count_features = pending_features
            store_features(future.result(), count_features)
        cache.flush()
        times = np.array([clock['time_s'] for clock in clocks])
        regular = (source_rate and np.isfinite(times).all() and times[0] >= 0 and times[-1] < source['duration_sec']
                   and np.all(np.abs(np.diff(times) - .04) <= .0002))
        events=[]
        if regular:
            full = np.memmap(cache, mode='c', dtype=np.float16, shape=(count, features_shape))
            if fused:
                motion_cache.flush()
                motion=np.memmap(motion_cache,mode='c',dtype=np.float16,shape=(count,2832))
                events=sequence.spot_context(full,motion,times)
                del motion
            else:
                events=sequence.spot_dense_features(full,times)
            del full
        for event in events:
            clock = clocks[event['frame_index']]
            event.update(source_pts=clock['pts'], source_time_base=clock['time_base'],
                         source_time_sec=clock['source_time_s'])
        write_editor_evidence(output,out,source,windows,events,clocks,manifest,args.bundle,
                              args.max_frames is not None,regular,kind,placement,event_encoder_batches,event_encoder_frames)
    return {'source': source, 'frames_processed': count,
            'scope': 'entire_video' if args.max_frames is None else 'requested_prefix',
            'state_windows': windows, 'timed_actions': events, 'timed_actions_status':
            'scored' if regular else 'unsupported_source_clock_requires_25_fps'}


def audio_result(args, manifest):
    from .audio_events import LocalSoundDetector, decode_audio, load_sound_thresholds
    path = checked_model(args.bundle, manifest, 'crowd_reaction')
    labels = path.with_suffix('.labels.json')
    thresholds = load_sound_thresholds(path.with_suffix('.thresholds.json'), path, labels)
    model = LocalSoundDetector(path, read_json(labels), args.device, thresholds)
    samples = decode_audio({'path': str(args.audio), 'has_audio': True})
    return {'sample_rate': 32000, 'samples': len(samples), 'events': model.detect(samples)}


def main(argv=None):
    import torch
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--bundle', type=Path, default=ROOT / 'models/match-analysis-four')
    parser.add_argument('--device', default='cpu')
    commands = parser.add_subparsers(dest='command', required=True)
    video = commands.add_parser('video', help='Evaluate the two shared visual backbones')
    video.add_argument('video', type=Path)
    video.add_argument('--max-frames', type=int)
    for mode in ('sound', 'transcribe'):
        commands.add_parser(mode).add_argument('audio', type=Path)
    for cmd in commands.choices.values():
        cmd.add_argument('--output', required=True, type=Path, help='New result directory')
    args = parser.parse_args(argv)
    tools = ROOT / '.local/tools/ffmpeg'
    if (not shutil.which('ffmpeg') or not shutil.which('ffprobe')) and (tools/'ffmpeg').is_file():
        os.environ['PATH'] = str(tools) + os.pathsep + os.environ.get('PATH', '')
    if getattr(args, 'max_frames', None) is not None and args.max_frames < 1:
        parser.error('--max-frames must be positive')
    manifest = read_json(args.bundle / 'manifest.json')
    from .consolidated_models import validate_manifest
    validate_manifest(manifest)
    torch.set_num_threads(3)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    if args.output.exists():
        raise FileExistsError(args.output)
    with tempfile.TemporaryDirectory(dir=args.output.parent) as temporary:
        directory = Path(temporary) / 'result'
        directory.mkdir()
        if args.command == 'video':
            result = analyze(args, manifest, directory)
        elif args.command == 'sound':
            result = audio_result(args, manifest)
        else:
            from .narration_asr import transcribe
            path = checked_model(args.bundle, manifest, 'narration_asr')
            result = transcribe(args.audio, path.parent, args.device)
        save_json(directory / 'result.json', {'manifest_sha256': digest(args.bundle / 'manifest.json'),
                                            'model_ids': [m['model_id'] for m in manifest['models'].values()], **result})
        directory.rename(args.output)
    print(args.output / 'result.json')


if __name__ == '__main__':
    main()
