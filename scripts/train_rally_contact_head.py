#!/usr/bin/env python3
"""Refine dense contact spotting using the shared VideoMAE's center-court patches."""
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
from scipy.special import expit, logit
import torch
from torch.nn import functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from volleymole.action_spotting import CLASSES, file_hash, soft_targets
from volleymole.rally_sequence import RallySequence
from volleymole.sequence_calibration import NetContactHead, preceding_spike_support, supported_block_logits
import train_action_spotter as spotting


def read_rows(manifests, split, model, cache):
    rows = []
    ids = set()
    for manifest in manifests:
        source = spotting.load_split(manifest, split)
        for s in source['samples']:
            key = s['source_frame_hash_manifest_sha256']
            if key in ids:
                raise ValueError('Duplicate rally in input manifests')
            ids.add(key)
            target = cache / (key+'.npz')
            if not target.exists():
                raw = sorted((source['root']/s['frame_directory']).glob('*.jpg'))
                if len(raw) != s['frames']:
                    raise ValueError('Source frame count changed')
                digest = hashlib.sha256()
                blocks = []
                for start in range(0, len(raw), 64):
                    frames = []
                    for path in raw[start:start+64]:
                        digest.update(f'{path.name} {file_hash(path)}\n'.encode())
                        frames.append(cv2.imread(str(path)))
                    blocks.append(model.dense_features(model.encode(frames), include_net=True))
                if digest.hexdigest() != key:
                    raise ValueError('Source frame hashes changed')
                full = np.concatenate(blocks)
                scores = model.action_probabilities(full[:, :7*768])
                logits = logit(np.clip(scores, 1e-6, 1-1e-6)).astype(np.float32)
                temp = target.with_suffix('.part.npz')
                np.savez(temp, net=full[::2, 7*768:].astype(np.float16), prior=logits)
                temp.replace(target)
            with np.load(target, allow_pickle=False) as record:
                x = np.repeat(record['net'], 2, axis=0)[:s['frames']]
                logits = record['prior']
            if x.shape != (s['frames'], NetContactHead.input_dim) or logits.shape != (s['frames'], 6):
                raise ValueError('Invalid dense contact feature cache')
            events = s['annotation_row']['events']
            rows.append({'sample':s,'source_manifest':str(manifest),'features':x,'prior':logits,'targets':soft_targets(events,s['frames'],25,.13),
                         'truth':[{'label':e['label'],'time_sec':e['frame']/25} for e in events]})
    return rows


def epoch_step(head, rows, optimizer, pos_weight, rng, device):
    clips = []
    for index, row in enumerate(rows):
        size = len(row['features'])
        length = min(144,size)
        for iteration in range(math.ceil(size / 144)):
            start = rng.randrange(size-length+1)
            clips.append((index,start,length))
            if iteration == 0 and row['targets'][:,4].max() > .9:
                peak = rng.choice(np.flatnonzero(row['targets'][:,4]>.9).tolist())
                start = max(0,min(size-length,peak-rng.randrange(length)))
                clips.append((index,start,length))
    rng.shuffle(clips)
    head.train()
    for start in range(0,len(clips),12):
        batch = clips[start:start+12]
        x = torch.zeros(len(batch),144,head.input_dim,device=device)
        prior = torch.zeros(len(batch),144,len(CLASSES),device=device)
        target = torch.zeros_like(prior)
        mask = torch.zeros(len(batch),144,1,device=device)
        for i,(index,offset,length) in enumerate(batch):
            row = rows[index]
            bounds = slice(offset,offset+length)
            x[i,:length] = torch.as_tensor(row['features'][bounds],device=device).float()
            prior[i,:length] = torch.as_tensor(row['prior'][bounds],device=device)
            target[i,:length] = torch.as_tensor(row['targets'][bounds],device=device)
            mask[i,:length] = 1
        prior = prior * (.85+.3*torch.rand(len(batch),1,6,device=device)) + torch.randn(len(batch),1,6,device=device)
        keep = torch.rand(len(batch),1,head.input_dim,device=device) > .15
        x = (x-head.mean) * keep.float() / .85 + head.mean
        scores = head(x,prior)
        loss = F.binary_cross_entropy_with_logits(scores,target,reduction='none',pos_weight=pos_weight)
        optimizer.zero_grad(set_to_none=True)
        ((loss*mask).sum()/(len(CLASSES)*mask.sum())).backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(),2.)
        optimizer.step()


@torch.inference_mode()
def validation(head, rows, nms):
    head.eval()
    predictions = [head.logits(row['features'],row['prior']) for row in rows]
    scores = {}
    for alpha in (0.,.35,.65,1.):
        probabilities = [expit((1-alpha)*row['prior'] + alpha*v) for row,v in zip(rows,predictions)]
        for bias in ((0.,) if not alpha else (-1.7,-1.15,-.75,-.4,0.,.35,.7,1.1,1.55)):
            scores[alpha,bias] = spotting.score_rows(rows,probabilities,float(expit(bias)),nms,.5)[0]
    selected = []
    for label in CLASSES:
        selected.append(max(scores,key=lambda k:(scores[k]['per_class'][label]['f1'] or 0)-.02*k[0]-.004*abs(k[1])))
    per_class = [scores[p]['per_class'][c] for p,c in zip(selected,CLASSES)]
    micro = spotting.evaluator.metrics({k:sum(m[k] for m in per_class) for k in ('tp','fp','fn')})
    macro = float(np.mean([m['f1'] or 0 for m in per_class]))
    return {'blend':[p[0] for p in selected],'bias':[p[1] for p in selected],'micro':micro,'macro':macro,
            'per_class':per_class,'objective':.45*micro['f1']+.55*macro}


@torch.inference_mode()
def fit_spike_support(head, selection, train, dev, nms):
    """Estimate spike-to-block timing on train and development only."""
    rows = train + dev
    blend = np.asarray(selection['blend'],dtype=np.float32)
    bias = np.asarray(selection['bias'],dtype=np.float32)
    labels, logits = [], []
    head.eval()
    for row in rows:
        local = head.logits(row['features'],row['prior'])
        logits.append((1-blend)*row['prior'] + blend*local - bias)
        labels.append(sorted(e['frame'] for e in row['sample']['annotation_row']['events'] if e['label']=='block'))
    match_ids = sorted({r['sample']['match_id'] for r in train})
    training_groups = [[i for i,r in enumerate(train) if r['sample']['match_id']==match] for match in match_ids]
    dev_groups = [[len(train)+i for i,r in enumerate(dev) if r['source_manifest']==manifest]
                  for manifest in sorted({r['source_manifest'] for r in dev})]
    all_dev = np.arange(len(train),len(rows))
    candidate_offsets = (-.85,-.45,0.,.35,.7,1.05)

    def peaks(values):
        candidates = np.flatnonzero((values >= min(candidate_offsets)) & (values >= np.r_[-np.inf,values[:-1]])
                                    & (values >= np.r_[values[1:],-np.inf]))
        selected = []
        for i in sorted(candidates,key=lambda k:(-float(values[k]),int(k))):
            if all(abs(i-j)>nms*25+1e-9 for j in selected):
                selected.append(i)
        return np.asarray(sorted(selected),dtype=int)

    def counts(predictions, truth, tolerance):
        i = j = tp = 0
        while i<len(predictions) and j<len(truth):
            if predictions[i]<truth[j]-tolerance:
                i += 1
            elif truth[j]<predictions[i]-tolerance:
                j += 1
            else:
                tp += 1
                i += 1
                j += 1
        return [tp,len(predictions)-tp,len(truth)-tp]

    def grouped_f1(counts, ix):
        tp,fp,fn = counts[ix].sum(0).T
        return 2*tp / np.maximum(1,2*tp+fp+fn)

    best = None
    for past,future in ((5,2),(9,3),(15,6)):
        support = [preceding_spike_support(x[:,3],past,future) for x in logits]
        for mode,weight in (('veto',0.),('veto',.5),('veto',1.),('veto',2.),('blend',.25),('blend',.5),('blend',.75)):
            if weight==0 and past!=5:
                continue
            values = [supported_block_logits(x[:,4],neighborhood,mode,weight) for x,neighborhood in zip(logits,support)]
            proposed = [peaks(x) for x in values]
            for cut in candidate_offsets:
                predictions = [p[x[p]>=cut] for p,x in zip(proposed,values)]
                tally = np.asarray([[counts(p,y,t) for t in (5,12.5,25)] for p,y in zip(predictions,labels)])
                train_score = np.mean([grouped_f1(tally,ix) for ix in training_groups],axis=0)
                pooled = grouped_f1(tally,all_dev)
                domain_floor = np.minimum.reduce([grouped_f1(tally,ix) for ix in dev_groups])
                score = float(np.dot([.2,.6,.2], .15*train_score+.55*pooled+.3*domain_floor))
                if best is None or score>best['objective']:
                    best = {'past':past,'future':future,'weight':weight,'mode':mode,'bias':cut,'objective':score,
                            'train_f1':train_score.tolist(),'validation_f1':pooled.tolist()}
    return best


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--checkpoint',required=True,type=Path)
    parser.add_argument('--train-manifest',required=True,action='append',type=Path)
    parser.add_argument('--validation-manifest',required=True,action='append',type=Path)
    parser.add_argument('--cache',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    parser.add_argument('--device',default='cpu')
    parser.add_argument('--block-support',action='store_true',help='Fit spike-to-block timing on train/development score streams')
    parser.add_argument('--epochs',default=30,type=int)
    args = parser.parse_args()
    if args.output.resolve()==args.checkpoint.resolve() or args.epochs<1:
        parser.error('Provide a separate output checkpoint and a positive training length')
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    torch.manual_seed(7176)
    rng = random.Random(7176)
    model = RallySequence.from_checkpoint(args.checkpoint,args.device)
    if model.calibration_config is None or model.net_config is not None:
        raise ValueError('Expected the cross-match calibrated parent model')
    cache = args.cache / f'{model.sha256}-{args.device.replace(":","-")}-{file_hash(ROOT/"src/volleymole/rally_sequence.py")[:16]}'
    cache.mkdir(exist_ok=True,parents=True)
    train = read_rows(args.train_manifest,'train',model,cache)
    dev = read_rows(args.validation_manifest,'val',model,cache)
    training_matches = {row['sample']['match_id'] for row in train}
    validation_matches = {row['sample']['match_id'] for row in dev}
    if training_matches & validation_matches:
        raise ValueError('Training and validation matches overlap')
    nms = model.inference['nms_sec']
    del model
    # Model construction for RGB extraction also initializes tensors. Seed the new head directly.
    torch.manual_seed(7176)
    head = NetContactHead().to(args.device)
    sample = np.concatenate([r['features'][::8].astype(np.float32) for r in train])
    head.mean.copy_(torch.as_tensor(sample.mean(0),device=args.device))
    head.scale.copy_(torch.as_tensor(sample.std(0).clip(.04),device=args.device))
    targets = np.concatenate([r['targets'] for r in train])
    positive = targets.sum(0)
    weight = torch.as_tensor(np.sqrt((len(targets)-positive)/(positive+1)).clip(1,16),device=args.device)
    optimizer = torch.optim.AdamW(head.parameters(),lr=.00045,weight_decay=.012)
    best, history = None, []
    for epoch in range(1,args.epochs+1):
        epoch_step(head,train,optimizer,weight,rng,args.device)
        if epoch in (2,4,7,10,14,18,24,30,args.epochs):
            item = validation(head,dev,nms)
            item['epoch'] = epoch
            history.append(item)
            if best is None or item['objective']>best['objective']:
                best = item
                chosen = copy.deepcopy(head.state_dict())
    record = torch.load(args.checkpoint,weights_only=True,map_location='cpu')
    record['net_expert'] = {'blend':best['blend'],'bias':best['bias']}
    record['state_dict'].update({'net_expert.'+k:v.cpu() for k,v in chosen.items()})
    block = None
    if args.block_support:
        head.load_state_dict(chosen)
        block = fit_spike_support(head,best,train,dev,nms)
        record['block_support'] = {k:block[k] for k in ('past','future','mode','weight','bias')}
    args.output.parent.mkdir(parents=True,exist_ok=True)
    temp = args.output.with_suffix('.tmp.pt')
    torch.save(record,temp)
    temp.replace(args.output)
    spotting.save_json(args.output.with_suffix('.json'),{'checkpoint_sha256':file_hash(args.output),'selected':best,
                      'history':history,'block_support_selection':block,'parent_sha256':file_hash(args.checkpoint),'train_clips':len(train),
                      'validation_clips':len(dev),'training_matches':sorted(training_matches),
                      'validation_matches':sorted(validation_matches),'test_labels_used_for_training_or_selection':False})


if __name__=='__main__':
    main()
