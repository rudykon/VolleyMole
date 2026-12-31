"""Train a dense 25-FPS action expert on shared court features, without an extra encoder."""
import argparse
import copy
import json
import random
from pathlib import Path

import numpy as np
import torch
from scipy.special import expit, logit
from torch.nn import functional as F

import train_action_spotter as metrics
from extract_court_temporal_features import ROOT, RUN, SPLITS
from volleymole.action_spotting import CLASSES, TemporalHead, dense_probabilities, soft_targets
from volleymole.common import digest, save_json
from volleymole.rally_sequence import RallySequence


OUT = RUN/'cross-task'
TEACHERS = ROOT/'runs/optimize-models'
PARENT = RUN/'temporal/cross-match/rally-sequence-videomae-base-bigru-multitask.pt'
MOTION_DIM = 2832


def rows(split):
    manifest = json.loads(SPLITS[split].read_text())
    result = []
    for item in manifest['samples']:
        key = item['source_frame_hash_manifest_sha256']
        x = np.load(OUT/'features'/(key+'.npy'),allow_pickle=False)
        if x.shape != (item['frames'],MOTION_DIM):
            raise ValueError('Invalid motion feature cache')
        events = item['annotation_row']['events']
        result.append({'features':x,'targets':soft_targets(events,len(x),item['fps'],sigma_sec=.12),
                       'key':key, 'sample':item,
                       'truth':[{'label':e['label'],'time_sec':e['frame']/item['fps']} for e in events]})
    return result


def init_from_teacher(student, teacher, train, device):
    cache = {}
    for folder in (ROOT/'runs/retrain-20261201/spotter/features', TEACHERS/'temporal/features'):
        for path in folder.glob('*.json'):
            meta = json.loads(path.read_text())
            cache[meta['source']] = path.with_suffix('.npy')
    features = np.concatenate([r['features'][::4].astype(np.float32) for r in train])
    with torch.no_grad():
        student.feature_mean.copy_(torch.as_tensor(features.mean(0), device=device))
        student.feature_scale.copy_(torch.as_tensor(features.std(0).clip(.012), device=device))
        design, targets = [], []
        for row in train:
            x = torch.as_tensor(row['features'][::3].copy(),device=device).float()
            design.append((x-student.feature_mean)/student.feature_scale)
            old = np.load(cache[row['key']],allow_pickle=False).astype(np.float32)
            y = torch.as_tensor(old[::3],device=device)
            targets.append(teacher.project[0]((y-teacher.feature_mean)/teacher.feature_scale))
            row['teacher_logits'] = logit(np.clip(dense_probabilities(teacher,old),1e-5,1-1e-5))
        x,y = torch.cat(design),torch.cat(targets)
        xm,ym = x.mean(0),y.mean(0)
        x -= xm
        y -= ym
        coef = torch.linalg.solve(x.T@x+300*torch.eye(x.shape[1],device=device),x.T@y)
        student.project[0].weight.copy_(coef.T)
        student.project[0].bias.copy_(ym-xm@coef)
    student.project[1].load_state_dict(teacher.project[1].state_dict())
    student.gru.load_state_dict(teacher.gru.state_dict())
    student.classifier.load_state_dict(teacher.classifier.state_dict())


def one_epoch(model,train,optimizer,pos,rng,device):
    model.train()
    windows = [(r, rng.randrange(max(1,len(r['features'])-143)), min(144,len(r['features'])))
               for r in train for _ in range((len(r['features'])+143)//144)]
    rng.shuffle(windows)
    for start in range(0,len(windows),8):
        group = windows[start:start+8]
        x = torch.zeros(len(group),144,MOTION_DIM,device=device)
        y = torch.zeros(len(group),144,6,device=device)
        old = torch.zeros_like(y)
        mask = torch.zeros(len(group),144,1,device=device)
        lengths = []
        for i,(r,t,n) in enumerate(group):
            x[i,:n] = torch.as_tensor(r['features'][t:t+n],device=device)
            y[i,:n] = torch.as_tensor(r['targets'][t:t+n],device=device)
            old[i,:n] = torch.as_tensor(r['teacher_logits'][t:t+n],device=device)
            lengths.append(n)
            mask[i,:n] = 1
        drop = (torch.rand(len(group),1,MOTION_DIM,device=device)>.12)/.88
        value = model((x-model.feature_mean)*drop+model.feature_mean,torch.tensor(lengths))
        supervised = F.binary_cross_entropy_with_logits(value,y,reduction='none',pos_weight=pos)
        loss = ((supervised+.024*(value-old).square())*mask).sum()/(mask.sum()*6)
        optimizer.zero_grad(set_to_none=True)
        loss.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),2)
        optimizer.step()


def base_scores(base, dataset, split):
    answer = []
    for row in dataset:
        key = row['key']
        folder = RUN/'temporal/vmae-features'
        cache = folder/(key+'.npy')
        if cache.is_file():
            inputs = np.repeat(np.load(cache,allow_pickle=False),2,axis=0)[:len(row['features'])]
        else:
            import cv2
            folder = SPLITS[split].parent/row['sample']['frame_directory']
            frames = [cv2.imread(str(p)) for p in sorted(folder.glob('*.jpg'))]
            inputs = base.dense_features(base.encode(frames))
        answer.append(logit(np.clip(base.action_probabilities(inputs),1e-5,1-1e-5)))
    return answer


def calibrate(dev,base,scores,nms):
    # Tune only on the designated development match. Lower gain is preferred on ties.
    choices = []
    for mix in (0.,.25,.5,.75,1.):
        combined = [expit((1-mix)*b+mix*m) for b,m in zip(base,scores)]
        for threshold in ((.5,) if mix==0 else (.18,.25,.32,.40,.5,.60,.70,.80)):
            stats,_ = metrics.score_rows(dev,combined,threshold,nms,.5)
            choices.append((mix,threshold,stats['per_class']))
    chosen = []
    for cls in CLASSES:
        mix,threshold,stats=max(choices,key=lambda item:(
            (item[2][cls]['f1'] or 0)-.018*item[0]-.008*abs(logit(item[1])), -item[0]))
        chosen.append({'mix':mix,'threshold':threshold,'dev_f1':stats[cls]['f1']})
    return chosen


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--fold',type=int,default=-1)
    args=parser.parse_args()
    device=args.device
    torch.manual_seed(812)
    torch.set_num_threads(2)
    rng=random.Random(812)
    train = rows('train')
    dev = rows('dev')
    if args.fold>=0:
        groups=sorted({r['sample']['match_id'] for r in train})
        held = set(groups[args.fold::3])
        dev=[r for r in train if r['sample']['match_id'] in held]
        train=[r for r in train if r['sample']['match_id'] not in held]
    assert not {r['sample']['match_id'] for r in train}&{r['sample']['match_id'] for r in dev}
    teacher = TemporalHead().to(device).eval()
    teacher.load_state_dict(torch.load(TEACHERS/'temporal/spotter.pt',weights_only=True))
    model=TemporalHead(input_dim=MOTION_DIM).to(device)
    init_from_teacher(model,teacher,train,device)
    opt=torch.optim.AdamW(model.parameters(),lr=.00028,weight_decay=.01)
    truth=np.concatenate([r['targets'] for r in train])
    pos=torch.as_tensor(np.sqrt((len(truth)-truth.sum(0))/(truth.sum(0)+1)).clip(1,15),device=device)
    if args.fold<0:
        base=RallySequence.from_checkpoint(PARENT,device)
        ved=base_scores(base,dev,'dev')
    best=-1
    for epoch in range(1,19):
        one_epoch(model,train,opt,pos,rng,device)
        if args.fold>=0:
            if epoch==18:
                folder=OUT/'oof'
                folder.mkdir(exist_ok=True)
                for r in dev:
                    np.save(folder/(r['key']+'.npy'),logit(np.clip(dense_probabilities(model,r['features']),1e-5,1-1e-5)))
            continue
        if epoch not in (3,6,10,14,18):
            continue
        logits=[logit(np.clip(dense_probabilities(model,r['features']),1e-5,1-1e-5)) for r in dev]
        choices=calibrate(dev,ved,logits,base.inference['nms_sec'])
        score=np.mean([d['dev_f1'] or 0 for d in choices])
        print(epoch,score,choices,flush=True)
        if score>best:
            best=score
            torch.save(copy.deepcopy(model).cpu().state_dict(),OUT/'head.pt')
            save_json(OUT/'dev-selection.json',{'epoch':epoch,'choices':choices,'development_macro':score,
                      'train_clips':len(train),'dev_clips':len(dev),'head_sha256':digest(OUT/'head.pt')})


if __name__=='__main__':
    main()
