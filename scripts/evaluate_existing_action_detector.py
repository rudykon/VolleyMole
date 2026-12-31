#!/usr/bin/env python3
"""Diagnostic for the already-installed YOLO action detector on original VNL labels.

The upstream training match list is not published with this checkpoint, so this
is not a leakage-free benchmark claim. No detection becomes a training label.
"""
import argparse
from datetime import datetime, timezone
import importlib.util
import json
from pathlib import Path
import sys
import time

import cv2
import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from volleymole.action_spotting import CLASSES, file_hash
from volleymole.models import ModelRegistry

spec = importlib.util.spec_from_file_location('train_actions', ROOT/'scripts/train_action_spotter.py')
benchmark = importlib.util.module_from_spec(spec); spec.loader.exec_module(benchmark)


def native_scores(results):
    rows = []
    for result in results:
        pairs = [] if result.boxes is None else zip(result.boxes.cls.cpu().tolist(), result.boxes.conf.cpu().tolist())
        rows.append([(result.names[int(cls)], confidence) for cls, confidence in pairs])
    return rows


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--manifest', type=Path, required=True)
    parser.add_argument('--split', choices=('val', 'test'), required=True)
    parser.add_argument('--device', default='cuda:2')
    parser.add_argument('--models', type=Path, help='模型目录，默认使用当前工作区选择')
    parser.add_argument('--box-head', choices=('routed','contact-expert'),
                        help='默认复现原动作框时间诊断，routed 可诊断剪辑器使用的多任务动作框')
    parser.add_argument('--cache', type=Path, default=Path('runs/action_accuracy/yolo_cache'))
    parser.add_argument('--configuration', type=Path, default=Path('runs/action_accuracy/yolo_val_configuration.json'))
    parser.add_argument('--report', type=Path, required=True)
    parser.add_argument('--exclude-manifest', type=Path)
    args = parser.parse_args()
    began = time.monotonic()
    if args.report.exists():
        parser.error('This report already exists; preserve the frozen diagnostic result')
    split = benchmark.load_split(args.manifest, args.split)
    registry = ModelRegistry(args.models)
    slot = 'court_perception' if registry.consolidated else 'action'
    entry = registry.verify([slot])[slot]
    weights_hash, model_id = entry['sha256'], entry['model_id']
    if args.box_head is None:
        args.box_head = 'contact-expert' if model_id == 'court-perception-yolo26x-class-experts' else 'routed'
    if args.split == 'test':
        configuration = json.loads(args.configuration.read_text())
        if (configuration['model_sha256'] != weights_hash or configuration['selected_on_split'] != 'val'
                or configuration.get('box_head','routed') != args.box_head):
            raise ValueError('Freeze the same detector configuration on val first')
        if set(configuration['validation_matches']) & set(split['original_matches']):
            raise ValueError('Validation match overlaps test match')
        if args.exclude_manifest:
            old = json.loads(args.exclude_manifest.read_text())
            if {r['video'] for r in old['samples']} & {r['video'] for r in split['samples']}:
                raise ValueError('Previously inspected diagnostic clips overlap sealed test')
    torch.set_num_threads(4); cv2.setNumThreads(1)
    if args.box_head == 'contact-expert':
        from volleymole.court_class_experts import MODEL_ID, ClassRoutedCourt
        from volleymole.court_perception import ACTION_NAMES
        from ultralytics.models.yolo.detect import DetectionPredictor
        from ultralytics.nn.tasks import DetectionModel
        if model_id != MODEL_ID:
            parser.error('contact-expert 需要含分类路由的球场感知模型')
        court = ClassRoutedCourt.from_checkpoint(entry['path'])
        contact = court.action.contact
        # Expose the original detector's full class scores from the already
        # folded expert, with its native diagnostic preprocessing and precision.
        config = torch.load(entry['path'], map_location='cpu', weights_only=True)['configs']['contact']
        view = DetectionModel(config, verbose=False)
        view.model = torch.nn.Sequential(contact.fused_first, *contact.tail)
        view.names = dict(enumerate(ACTION_NAMES))
        model = DetectionPredictor(overrides={'device':args.device,'imgsz':640,'conf':.001,'iou':.45,
                                             'rect':True,'save':False,'verbose':False,'half':args.device.startswith('cuda')})
        model.setup_model(model=view.eval(), verbose=False)
        names = view.names
        def detect(frames):
            return native_scores(model(source=frames))
    elif registry.consolidated:
        from volleymole.consolidated_inference import load_court
        from volleymole.court_perception import ACTION_NAMES
        model = load_court(registry.consolidated, Path(entry['path']), args.device)
        names = dict(enumerate(ACTION_NAMES))
        def detect(frames):
            return [[(b['class'], b['confidence']) for b in row['actions']]
                    for row in model.detections(frames, roles=('actions',), confidence=.001)]
    else:
        from ultralytics import YOLO
        model = YOLO(entry['path'])
        names = model.names
        def detect(frames):
            results = model.predict(frames, device=args.device, imgsz=640, conf=.001, iou=.45,
                                    half=args.device.startswith('cuda'), verbose=False)
            return native_scores(results)
    rows, probabilities = [], []
    args.cache.mkdir(parents=True, exist_ok=True)
    for sample in split['samples']:
        directory = split['root']/sample['frame_directory']
        paths = sorted(directory.glob('*.jpg'))
        if [p.name for p in paths] != [f'{i:06d}.jpg' for i in range(sample['frames'])]:
            raise ValueError('Source frame sequence is not complete')
        native = not registry.consolidated or args.box_head == 'contact-expert'
        identity = {'source_frame_hash':sample['source_frame_hash_manifest_sha256'], 'weights_sha256':weights_hash,
                    'inference':{'imgsz':640, 'conf':.001, 'iou':.45, 'box_head':args.box_head,
                                 'device':args.device, 'fp16':native and args.device.startswith('cuda')}}
        import hashlib
        original_hash = hashlib.sha256()
        for path in paths:
            original_hash.update(f'{path.name} {file_hash(path)}\n'.encode())
        if original_hash.hexdigest() != identity['source_frame_hash']:
            raise ValueError('Original JPEG evidence changed')
        signature = hashlib.sha256(json.dumps(identity, sort_keys=True).encode()).hexdigest()
        cache = args.cache/(signature+'.npy')
        if cache.exists():
            scores = np.load(cache, allow_pickle=False)
        else:
            scores = np.zeros((len(paths), len(CLASSES)), dtype=np.float32)
            for start in range(0, len(paths), 32):
                frames = [cv2.imread(str(path)) for path in paths[start:start+32]]
                for index, boxes in enumerate(detect(frames)):
                    for label, conf in boxes:
                        if label in CLASSES:
                            column = CLASSES.index(label)
                            scores[start+index, column] = max(scores[start+index, column], float(conf))
            np.save(cache, scores, allow_pickle=False)
            benchmark.save_json(cache.with_suffix('.json'), identity)
        if scores.shape != (sample['frames'], len(CLASSES)) or not np.isfinite(scores).all():
            raise ValueError('Invalid cached detector evidence')
        probabilities.append(scores)
        rows.append({'sample':sample, 'truth':[{'label':e['label'], 'time_sec':e['frame']/sample['fps']}
                                             for e in sample['annotation_row']['events']]})
        print(f"YOLO {sample['video']} ({sample['frames']} frames)", flush=True)
    if args.split == 'val':
        selected = benchmark.choose_validation(rows, probabilities)
        configuration = {'selected_on_split':'val', 'model_sha256':weights_hash, 'box_head':args.box_head,
            'threshold':selected['threshold'], 'nms_sec':selected['nms_sec'],
            'frozen_at_utc':datetime.now(timezone.utc).isoformat(),
            'validation_manifest_sha256':split['manifest_sha256'], 'validation_matches':split['original_matches'],
            'source_training_match_overlap':'unknown; diagnostic only', 'selection':selected}
        benchmark.save_json(args.configuration, configuration)
    metrics = {}
    for tolerance in (.2, .5, 1.):
        metrics[str(tolerance)], predictions = benchmark.score_rows(rows, probabilities,
            configuration['threshold'], configuration['nms_sec'], tolerance)
    report = {'benchmark':'YOLO player-action detection on original VNL event labels', 'split':args.split,
        'complete':True, 'expected_clips':len(rows), 'completed_clips':len(rows), 'failures':[],
        'model_id':model_id, 'model_sha256':weights_hash, 'configuration':configuration, 'metrics':metrics,
        'class_names':names, 'predictions':predictions, 'new_annotations_created':False,
        'elapsed_sec':time.monotonic()-began, 'manifest_sha256':split['manifest_sha256'],
        'limitations':['Unknown original detector training match list; do not assert leakage-free generalization.',
                      'No score class in this checkpoint; all six-class metrics count missed original score events.',
                      'Frame object-action confidence is not a verified contact, outcome, or humor label.']}
    benchmark.save_json(args.report, report)
    print(json.dumps({'metrics':metrics, 'elapsed_sec':time.monotonic()-began}), flush=True)


if __name__ == '__main__': main()
