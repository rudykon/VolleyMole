#!/usr/bin/env python3
"""Train action spotting on the existing rally-state VideoMAE using disjoint VNL match splits."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
import math
from pathlib import Path
import random
import sys

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volleymole.action_spotting import CLASSES, FrozenRGB, TemporalHead, dense_probabilities, file_hash, soft_targets
from volleymole.rally_sequence import MODEL_ID, STATE_LABELS, RallySequence
import train_action_spotter as spotting


def read_evidence(split, sequence, teacher_encoder, cache, training):
    """Cache only immutable source JPEGs with the exact encoder and preprocessing policy."""
    teacher = spotting.features_for(split, teacher_encoder, cache / 'teacher', 64) if training else None
    rows = []
    for i, sample in enumerate(split['samples']):
        key = sample['source_frame_hash_manifest_sha256']
        path = cache / f'{key}.npy'
        if not path.is_file():
            folder = split['root'] / sample['frame_directory']
            paths = sorted(folder.glob('*.jpg'))
            digest = hashlib.sha256()
            for j, frame in enumerate(paths):
                if frame.name != f'{j:06d}.jpg':
                    raise ValueError(f'Nonconsecutive frames for {sample["video"]}')
                digest.update(f'{frame.name} {file_hash(frame)}\n'.encode())
            if digest.hexdigest() != key or len(paths) != sample['frames']:
                raise ValueError(f'Source frame identity changed for {sample["video"]}')
            features = []
            for start in range(0, len(paths), 64):
                frames = [cv2.imread(str(p)) for p in paths[start:start+64]]
                features.append(sequence.dense_features(sequence.encode(frames))[::2].astype(np.float16))
            temporary = path.with_suffix('.part.npy')
            np.save(temporary, np.concatenate(features), allow_pickle=False)
            temporary.replace(path)
        features = np.repeat(np.load(path, allow_pickle=False), 2, 0)[:sample['frames']]
        if features.shape != (sample['frames'], 7*768) or not np.isfinite(features).all():
            raise ValueError('Invalid tubelet feature cache')
        events = sample['annotation_row']['events']
        row = {'sample':sample, 'features':features, 'targets':soft_targets(events, len(features), 25, .13),
               'truth':[{'label':e['label'], 'time_sec':e['frame']/25} for e in events]}
        if training:
            row['teacher'] = teacher[i]['features']
        rows.append(row)
    return rows


@torch.no_grad()
def initialize_head(head, teacher, rows, device):
    features = np.concatenate([row['features'][::4].astype(np.float32) for row in rows])
    head.feature_mean.copy_(torch.as_tensor(features.mean(0), device=device))
    head.feature_scale.copy_(torch.as_tensor(features.std(0).clip(.015), device=device))
    del features
    inputs, targets = [], []
    for row in rows:
        x = torch.as_tensor(row['features'][::3].copy(), device=device).float()
        y = torch.as_tensor(row['teacher'][::3].copy(), device=device).float()
        inputs.append((x-head.feature_mean)/head.feature_scale)
        targets.append(teacher.project[0]((y-teacher.feature_mean)/teacher.feature_scale))
        scores = dense_probabilities(teacher, row['teacher'])
        row['teacher_logits'] = torch.logit(torch.as_tensor(scores), eps=1.e-5).numpy()
    x, y = torch.cat(inputs), torch.cat(targets)
    x_center, y_center = x.mean(0), y.mean(0)
    x -= x_center
    y -= y_center
    coefficients = torch.linalg.solve(x.T @ x + 500*torch.eye(x.shape[1], device=device), x.T @ y)
    head.project[0].weight.copy_(coefficients.T)
    head.project[0].bias.copy_(y_center - x_center @ coefficients)
    head.project[1].load_state_dict(teacher.project[1].state_dict())
    head.gru.load_state_dict(teacher.gru.state_dict())
    head.classifier.load_state_dict(teacher.classifier.state_dict())


def train_epoch(head, rows, optimizer, positive_weight, rng, device):
    draws = []
    for i, row in enumerate(rows):
        n = len(row['features'])
        length = min(n, 144)
        for _ in range(math.ceil(n / 144)):
            draws.append((i, rng.randrange(n-length+1), length))
    rng.shuffle(draws)
    head.train()
    for start in range(0, len(draws), 8):
        batch = draws[start:start+8]
        x = torch.zeros(len(batch), 144, 7*768, device=device)
        y = torch.zeros(len(batch), 144, len(CLASSES), device=device)
        anchor = torch.zeros_like(y)
        mask = torch.zeros(len(batch), 144, 1, device=device)
        lengths = []
        for i, (j, offset, n) in enumerate(batch):
            row = rows[j]
            x[i, :n] = torch.as_tensor(row['features'][offset:offset+n], device=device)
            y[i, :n] = torch.as_tensor(row['targets'][offset:offset+n], device=device)
            anchor[i, :n] = torch.as_tensor(row['teacher_logits'][offset:offset+n], device=device)
            mask[i, :n] = 1
            lengths.append(n)
        keep = torch.rand(x.shape[0], 1, x.shape[2], device=device) > .1
        x = (x-head.feature_mean) * keep.float() / .9 + head.feature_mean
        prediction = head(x, torch.tensor(lengths))
        event_loss = F.binary_cross_entropy_with_logits(prediction, y, pos_weight=positive_weight, reduction='none')
        loss = ((event_loss + .019 * (prediction-anchor).square()) * mask).sum() / (6*mask.sum())
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 2.)
        optimizer.step()


def validate(head, rows):
    probabilities = [dense_probabilities(head, row['features']) for row in rows]
    grid = (.08, .14, .22, .32, .42, .5, .58, .68, .76, .85, .92)
    best = None
    for nms in (.55, .85, 1.2, 1.6):
        scores = {t:spotting.score_rows(rows, probabilities, t, nms, .5)[0] for t in grid}
        pooled = max(grid, key=lambda t:scores[t]['micro']['f1'] or 0.)
        cuts = [max(grid, key=lambda t:(scores[t]['per_class'][label]['f1'] or 0.) - .035*abs(math.log(t/pooled)))
                for label in CLASSES]
        per_class = [scores[t]['per_class'][c] for t,c in zip(cuts, CLASSES)]
        micro = spotting.evaluator.metrics({k:sum(row[k] for row in per_class) for k in ('tp', 'fp', 'fn')})
        macro = float(np.mean([r['f1'] or 0. for r in per_class]))
        objective = .75 * micro['f1'] + .25 * macro
        if best is None or objective > best['objective']:
            best = dict(objective=objective, micro=micro, macro=macro, thresholds=cuts, nms_sec=nms)
    return best


def write_match_folds(directory, rows, teacher, epochs, seed, device, source_hash):
    """Generate logits for matches excluded from fitting their own student head."""
    directory.mkdir(exist_ok=True, parents=True)
    matches = sorted({r['sample']['match_id'] for r in rows})
    if len(matches) < 3:
        raise ValueError('Cross-match calibration needs at least three distinct training matches')
    folds = []
    for index in range(3):
        torch.manual_seed(seed)
        rng = random.Random(seed)
        held_matches = set(matches[index::3])
        training = [r for r in rows if r['sample']['match_id'] not in held_matches]
        held = [r for r in rows if r['sample']['match_id'] in held_matches]
        head = TemporalHead(input_dim=7*768).to(device)
        initialize_head(head, teacher, training, device)
        all_targets = np.concatenate([r['targets'] for r in training])
        positive = all_targets.sum(0)
        weight = torch.as_tensor(np.sqrt((len(all_targets)-positive)/(positive+1)).clip(1, 15), device=device)
        optimizer = torch.optim.AdamW(head.parameters(), lr=.00025, weight_decay=.01)
        for _ in range(epochs):
            train_epoch(head, training, optimizer, weight, rng, device)
        records = {}
        for row in held:
            source = row['sample']['source_frame_hash_manifest_sha256']
            scores = dense_probabilities(head, row['features'])
            path = directory / f'{source}.npy'
            temp = path.with_suffix('.part.npy')
            np.save(temp, torch.logit(torch.as_tensor(scores), eps=1.e-6).numpy(), allow_pickle=False)
            temp.replace(path)
            records[source] = file_hash(path)
        folds.append({'held_matches':sorted(held_matches), 'training_matches':sorted(set(matches)-held_matches),
                      'predictions':records})
    spotting.save_json(directory / 'folds.json', {'source_manifest_sha256':source_hash, 'folds':folds, 'epochs':epochs})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state', type=Path, required=True, help='Re-trained VideoMAE directory')
    parser.add_argument('--teacher-head', type=Path, required=True, help='Re-trained action-spotting BiGRU checkpoint')
    parser.add_argument('--teacher-backbone', type=Path, required=True, help='Pinned original torchvision ResNet18')
    parser.add_argument('--train-manifest', type=Path, required=True)
    parser.add_argument('--validation-manifest', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--cache', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    parser.add_argument('--oof-directory', type=Path, help='Also generate match-isolated logits for optional calibration')
    parser.add_argument('--epochs', type=int, default=22)
    parser.add_argument('--seed', type=int, default=171)
    args = parser.parse_args()
    if args.epochs < 1:
        parser.error('Expected at least one epoch')
    torch.manual_seed(args.seed)
    rng = random.Random(args.seed)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    train = spotting.load_split(args.train_manifest, 'train')
    dev = spotting.load_split(args.validation_manifest, 'val')
    spotting.check_training_separation(train, dev)
    reference = VideoMAEForVideoClassification.from_pretrained(args.state, local_files_only=True)
    processor = VideoMAEImageProcessor.from_pretrained(args.state, local_files_only=True)
    if tuple(reference.config.id2label[k] for k in range(3)) != STATE_LABELS:
        raise ValueError('Unexpected state classifier ontology')
    inference = {'fps':25., 'window':192, 'stride':96, 'threshold':.5, 'nms_sec':1.2}
    sequence = RallySequence(reference.config.to_dict(), processor.to_dict(), inference).to(args.device).eval()
    sequence.visual.load_state_dict(reference.state_dict())
    if torch.device(args.device).type == 'cuda':
        sequence.visual.half()
    teacher_encoder = FrozenRGB(args.teacher_backbone).to(args.device).eval()
    teacher = TemporalHead().to(args.device).eval()
    teacher.load_state_dict(torch.load(args.teacher_head, weights_only=True, map_location=args.device))
    teacher_manifest = json.loads(args.teacher_head.with_suffix('.manifest.json').read_text())
    if teacher_manifest['checkpoint_sha256'] != file_hash(args.teacher_head):
        raise ValueError('Action teacher hash differs from its training manifest')
    if set(teacher_manifest['training_matches']) & set(dev['original_matches']):
        raise ValueError('Development match used to fit the teacher')
    cache = args.cache / f"{file_hash(args.state/'model.safetensors')}-{args.device.replace(':', '-')}-{file_hash(ROOT/'src/volleymole/rally_sequence.py')[:16]}"
    cache.mkdir(exist_ok=True, parents=True)
    train_rows = read_evidence(train, sequence, teacher_encoder, cache, training=True)
    dev_rows = read_evidence(dev, sequence, teacher_encoder, cache, training=False)
    head = sequence.spotter
    initialize_head(head, teacher, train_rows, args.device)
    all_targets = np.concatenate([row['targets'] for row in train_rows])
    positive = all_targets.sum(0)
    pos_weight = torch.as_tensor(np.sqrt((len(all_targets)-positive)/(positive+1)).clip(1,15), device=args.device)
    optimizer = torch.optim.AdamW(head.parameters(), lr=.00025, weight_decay=.01)
    best, history = None, []
    for epoch in range(args.epochs+1):
        if epoch:
            train_epoch(head, train_rows, optimizer, pos_weight, rng, args.device)
        if epoch not in (0,1,2,4,6,8,10,12,15,18,22,args.epochs):
            continue
        item = validate(head, dev_rows)
        item['epoch'] = epoch
        history.append(item)
        if best is None or item['objective'] > best['objective']:
            best = item
            chosen = copy.deepcopy(head.state_dict())
    head.load_state_dict(chosen)
    with torch.no_grad():
        head.classifier.bias.sub_(torch.logit(torch.tensor(best['thresholds'], device=args.device)))
    # Preserve the state backbone and classifier in their original storage precision.
    sequence.cpu().float()
    sequence.visual.load_state_dict(reference.state_dict())
    inference['nms_sec'] = best['nms_sec']
    args.output.parent.mkdir(parents=True, exist_ok=True)
    temporary = args.output.with_suffix('.tmp.pt')
    torch.save({'model_id':MODEL_ID, 'visual_config':reference.config.to_dict(), 'processor':processor.to_dict(),
                'state_labels':list(STATE_LABELS), 'action_labels':list(CLASSES), 'inference':inference,
                'state_dict':sequence.state_dict()}, temporary)
    temporary.replace(args.output)
    spotting.save_json(args.output.with_suffix('.json'), {'checkpoint_sha256':file_hash(args.output), 'selection':best,
                      'history':history, 'training_clips':len(train_rows), 'development_clips':len(dev_rows),
                      'teacher_state_sha256':file_hash(args.state/'model.safetensors'),
                      'teacher_action_sha256':file_hash(args.teacher_head), 'seed':args.seed,
                      'test_labels_used_for_training_or_selection':False})

    if args.oof_directory:
        write_match_folds(args.oof_directory, train_rows, teacher, best['epoch'], args.seed, args.device, train['manifest_sha256'])


if __name__ == '__main__':
    main()
