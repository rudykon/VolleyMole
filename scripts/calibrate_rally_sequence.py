#!/usr/bin/env python3
"""Learn cross-match action-score calibration from held-out training-fold predictions."""
from __future__ import annotations

import argparse
import copy
import hashlib
import json
from pathlib import Path
import sys

import cv2
import numpy as np
from scipy.special import expit, logit
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/'src'))
from volleymole.action_spotting import CLASSES, file_hash, soft_targets
from volleymole.rally_sequence import RallySequence
from volleymole.sequence_calibration import SequenceCalibration
import train_action_spotter as spotting


def samples(split):
    rows = []
    for sample in split['samples']:
        events = sample['annotation_row']['events']
        rows.append({'sample':sample, 'targets':soft_targets(events, sample['frames'], 25, .13),
                     'truth':[{'label':e['label'], 'time_sec':e['frame']/25} for e in events]})
    return rows


def fold_logits(directory, split):
    metadata = json.loads((directory / 'folds.json').read_text())
    if metadata['source_manifest_sha256'] != split['manifest_sha256']:
        raise ValueError('Out-of-fold logits came from another training manifest')
    records = {}
    for fold in metadata['folds']:
        if set(fold['held_matches']) & set(fold['training_matches']):
            raise ValueError('A calibration match was used to fit its own student')
        for key, digest in fold['predictions'].items():
            if key in records:
                raise ValueError('Duplicate out-of-fold scores')
            records[key] = set(fold['held_matches']), digest
    logits = []
    for sample in split['samples']:
        key = sample['source_frame_hash_manifest_sha256']
        path = directory / (key+'.npy')
        matches, expected = records[key]
        if sample['match_id'] not in matches or file_hash(path) != expected:
            raise ValueError(f'Unverified out-of-fold scores for {sample["video"]}')
        x = np.load(path, allow_pickle=False)
        if x.shape != (sample['frames'], len(CLASSES)) or not np.isfinite(x).all():
            raise ValueError('Invalid calibration stream')
        logits.append(x)
    return logits


def validation_logits(model, split, raw_thresholds):
    rows = []
    for sample in split['samples']:
        paths = sorted((split['root']/sample['frame_directory']).glob('*.jpg'))
        if len(paths) != sample['frames']:
            raise ValueError('Validation video coverage changed')
        digest = hashlib.sha256()
        features = []
        for start in range(0, len(paths), 64):
            group = paths[start:start+64]
            frames = []
            for path in group:
                digest.update(f'{path.name} {file_hash(path)}\n'.encode())
                frames.append(cv2.imread(str(path)))
            features.append(model.dense_features(model.encode(frames)))
        if digest.hexdigest() != sample['source_frame_hash_manifest_sha256']:
            raise ValueError('Validation frame bytes changed')
        score = model.action_probabilities(np.concatenate(features))
        rows.append(logit(np.clip(score, 1e-6, 1-1e-6)) + logit(raw_thresholds))
    return rows


def operating_points(train_rows, train_probs, dev_rows, dev_probs):
    grid = (.015,.03,.055,.085,.12,.17,.22,.28,.36,.44,.54,.66,.78)
    best = None
    for nms in (.6,.9,1.2):
        train = {t:spotting.score_rows(train_rows, train_probs, t, nms, .5)[0] for t in grid}
        dev = {t:spotting.score_rows(dev_rows, dev_probs, t, nms, .5)[0] for t in grid}
        cuts = []
        for label in CLASSES:
            cuts.append(max(grid, key=lambda t:.7*(train[t]['per_class'][label]['f1'] or 0.)
                            + .3*(dev[t]['per_class'][label]['f1'] or 0.)))
        results = []
        for region in (train,dev):
            per_class = [region[t]['per_class'][c] for c,t in zip(CLASSES,cuts)]
            micro = spotting.evaluator.metrics({k:sum(m[k] for m in per_class) for k in ('tp','fp','fn')})
            macro = float(np.mean([m['f1'] or 0 for m in per_class]))
            results.append((macro+micro['f1'])/2)
        objective = .45*results[0] + .55*results[1]
        if best is None or objective > best['objective']:
            best = {'objective':objective, 'thresholds':cuts, 'nms_sec':nms}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint', type=Path, required=True)
    parser.add_argument('--training-record', type=Path, help='Training record emitted with the base student')
    parser.add_argument('--train-manifest', type=Path, required=True)
    parser.add_argument('--validation-manifest', type=Path, required=True)
    parser.add_argument('--oof-directory', type=Path, required=True)
    parser.add_argument('--output', type=Path, required=True)
    parser.add_argument('--device', default='cpu')
    args = parser.parse_args()
    if args.output.resolve() == args.checkpoint.resolve():
        parser.error('Use a new output file for the calibrated student')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(392)
    rng = np.random.default_rng(921)
    train_split = spotting.load_split(args.train_manifest, 'train')
    dev_split = spotting.load_split(args.validation_manifest, 'val')
    spotting.check_training_separation(train_split, dev_split)
    rec = json.loads((args.training_record or args.checkpoint.with_suffix('.json')).read_text())
    if rec['checkpoint_sha256'] != file_hash(args.checkpoint):
        raise ValueError('Base checkpoint differs from the training record')
    raw = np.asarray(rec['selection']['thresholds'], dtype=np.float32)
    model = RallySequence.from_checkpoint(args.checkpoint, args.device)
    if model.calibration_config is not None:
        raise ValueError('Expected the uncalibrated trained student')
    tr, dev = samples(train_split), samples(dev_split)
    training = fold_logits(args.oof_directory, train_split)
    validation = validation_logits(model, dev_split, raw)
    del model
    chosen = []
    for match in sorted({r['sample']['match_id'] for r in tr}):
        chosen.extend([i for i,r in enumerate(tr) if r['sample']['match_id']==match][::2])
    calibration_rows = [tr[i] for i in chosen]
    net = SequenceCalibration().to(args.device)
    targets = torch.as_tensor(np.concatenate([r['targets'] for r in tr]), device=args.device)
    pos = ((len(targets)-targets.sum(0))/(targets.sum(0)+1)).sqrt().clamp(1,15)
    optimizer = torch.optim.AdamW(net.parameters(), lr=.0015, weight_decay=.018)
    dev_features = [torch.as_tensor(net.inputs(x),device=args.device) for x in validation]
    fixed_features = [torch.as_tensor(net.inputs(training[i]),device=args.device) for i in chosen]
    best, history = None, []
    for epoch in range(1,61):
        inputs = []
        for item in training:
            if rng.random() < .85:
                item = item * rng.uniform(.8,1.22,(1,6)).astype(np.float32) + rng.normal(0.,.9,(1,6)).astype(np.float32)
            inputs.append(net.inputs(item))
        x = torch.as_tensor(np.concatenate(inputs), device=args.device)
        for index in torch.randperm(len(x), device=args.device).split(512):
            loss = F.binary_cross_entropy_with_logits(net(x[index]), targets[index], pos_weight=pos)
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 2.)
            optimizer.step()
        if epoch not in (3,8,16,30,45,60):
            continue
        with torch.inference_mode():
            a = [net(t).cpu().numpy() for t in fixed_features]
            b = [net(t).cpu().numpy() for t in dev_features]
        for mixing in (0.,.25):
            train_probs = [expit((1-mixing)*c + mixing*training[i]) for c,i in zip(a, chosen)]
            dev_probs = [expit((1-mixing)*c + mixing*v) for c,v in zip(b, validation)]
            item = operating_points(calibration_rows,train_probs,dev,dev_probs)
            item.update(epoch=epoch, mixing=mixing)
            history.append(item)
            if best is None or item['objective'] > best['objective']:
                best = item
                weights = copy.deepcopy(net.state_dict())
    record = torch.load(args.checkpoint, map_location='cpu', weights_only=True)
    record['calibration'] = {'mixing':best['mixing'],'raw_thresholds':raw.tolist(),'thresholds':best['thresholds']}
    record['inference']['nms_sec'] = best['nms_sec']
    record['state_dict'].update({'calibration.'+k:v.cpu() for k,v in weights.items()})
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temporary = args.output.with_suffix('.tmp.pt')
    torch.save(record,temporary)
    temporary.replace(args.output)
    spotting.save_json(args.output.with_suffix('.json'),{'checkpoint_sha256':file_hash(args.output),'selection':best,
                      'history':history,'parent_sha256':file_hash(args.checkpoint),'train_clips':len(tr),
                      'validation_clips':len(dev),'test_labels_used_for_training_or_selection':False})


if __name__=='__main__':
    main()
