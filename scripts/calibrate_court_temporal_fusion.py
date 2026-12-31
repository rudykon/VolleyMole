"""Calibrate the two clocks with out-of-match training predictions and a separate dev match."""
import argparse
import copy
import json

import numpy as np
import torch
from scipy.special import expit, logit
from torch.nn import functional as F

from fit_court_temporal_head import CLASSES, OUT, PARENT, RUN, SPLITS, base_scores, metrics, rows
from volleymole.action_spotting import TemporalHead, dense_probabilities
from volleymole.common import digest, save_json
from volleymole.court_conditioned_sequence import CourtConditionedSequence, MODEL_ID, MotionCalibration
from volleymole.rally_sequence import RallySequence


def parent_oof(model, raw):
    config=model.calibration_config
    device=next(model.calibration.parameters()).device
    with torch.no_grad():
        adjusted=model.calibration(torch.as_tensor(model.calibration.inputs(raw),device=device)).cpu().numpy()
    return adjusted*(1-config['mixing'])+raw*config['mixing']-logit(np.asarray(config['thresholds'],dtype=np.float32))


def grid_score(train,dev,ta,da,te,de,tm,dm,nms):
    result=[None]*6
    for a,b in ((0,0),(.25,0),(.5,0),(.75,0),(1.,0),(0,.5),(0,.75),(0,1.),(.5,.25)):
        ts=[expit(x*(1-a-b)+y*a+z*b) for x,y,z in zip(ta,te,tm)]
        ds=[expit(x*(1-a-b)+y*a+z*b) for x,y,z in zip(da,de,dm)]
        values=(.5,) if not a+b else (.15,.22,.3,.38,.45,.5,.58,.66)
        for threshold in values:
            t=metrics.score_rows(train,ts,threshold,nms,.5)[0]['per_class']
            d=metrics.score_rows(dev,ds,threshold,nms,.5)[0]['per_class']
            for i,c in enumerate(CLASSES):
                f1t=t[c]['f1'] or 0
                f1d=d[c]['f1'] or 0
                score=.50*f1t+.50*f1d-.012*(a+b)-.006*abs(logit(threshold))
                item=(score,1-a-b,a,b,threshold,f1t,f1d)
                if result[i] is None or item[0]>result[i][0]:
                    result[i]=item
    routing={k:[float(s[i]) for s in result] for i,k in enumerate(
        ('quality','base_weight','expert_weight','motion_weight','thresholds','training_f1','development_f1'))}
    return float(np.mean(routing['quality'])),routing


def freeze(device):
    rng=np.random.default_rng(1147)
    torch.manual_seed(1147)
    train,dev=rows('train'),rows('dev')
    base=RallySequence.from_checkpoint(PARENT,device)
    motion=TemporalHead(input_dim=2832).to(device).eval()
    mstate=torch.load(OUT/'head.pt',weights_only=True)
    motion.load_state_dict(mstate)
    raw=[np.load(RUN/'temporal/out-of-fold'/(r['key']+'.npy')).astype(np.float32) for r in train]
    ta=[parent_oof(base,x).astype(np.float32) for x in raw]
    tm=[np.load(OUT/'oof'/(r['key']+'.npy')).astype(np.float32) for r in train]
    da=base_scores(base,dev,'dev')
    dm=[logit(np.clip(dense_probabilities(motion,r['features']),1e-5,1-1e-5)) for r in dev]
    cal=MotionCalibration().to(device)
    train_index=list(range(0,len(train),2))
    y=torch.as_tensor(np.concatenate([r['targets'] for r in train]),device=device)
    pos=torch.sqrt((len(y)-y.sum(0))/(1+y.sum(0))).clamp(1,18)
    opt=torch.optim.AdamW(cal.parameters(),lr=.0012,weight_decay=.02)
    xt=[torch.as_tensor(cal.input_array(ta[i],tm[i]),device=device) for i in train_index]
    xd=[torch.as_tensor(cal.input_array(x,z),device=device) for x,z in zip(da,dm)]
    best=-1
    trials=[]
    for epoch in range(1,41):
        xs=[]
        for x,z in zip(ta,tm):
            def noise(q):
                return q*rng.uniform(.78,1.24,(1,6)).astype(np.float32)+rng.normal(0,.8,(1,6)).astype(np.float32)
            xs.append(cal.input_array(noise(x),noise(z)))
        x=torch.as_tensor(np.concatenate(xs),device=device)
        for ind in torch.randperm(len(y),device=device).split(1024):
            loss=F.binary_cross_entropy_with_logits(cal(x[ind]),y[ind],pos_weight=pos)
            opt.zero_grad(set_to_none=True)
            loss.backward()
            opt.step()
        if epoch in (8,20,40):
            with torch.no_grad():
                te=[cal(q).cpu().numpy() for q in xt]
                de=[cal(q).cpu().numpy() for q in xd]
            score,routing=grid_score([train[i] for i in train_index],dev,[ta[i] for i in train_index],
                                     da,te,de,[tm[i] for i in train_index],dm,base.inference['nms_sec'])
            trials.append({'epoch':epoch,'score':score,'routing':routing})
            print(epoch,score,routing,flush=True)
            if score>best:
                best=score
                selected=copy.deepcopy(cal).cpu().state_dict(),routing,epoch
    state,routing,epoch=selected
    record=torch.load(PARENT,map_location='cpu',weights_only=True)
    record.update(model_id=MODEL_ID,routing=routing)
    record['state_dict'].update({'motion.'+k:v for k,v in mstate.items()})
    record['state_dict'].update({'motion_calibration.'+k:v for k,v in state.items()})
    path=OUT/(MODEL_ID+'.pt')
    torch.save(record,path)
    save_json(OUT/'freeze.json',{'checkpoint_sha256':digest(path),'train_groups':sorted({r['sample']['match_id'] for r in train}),
              'dev_groups':sorted({r['sample']['match_id'] for r in dev}),'parent_sha256':digest(PARENT),
              'selected_epoch':epoch,'routing':routing,'trials':trials,'test_labels_used_for_training_or_selection':False})


def evaluate(device):
    path=OUT/(MODEL_ID+'.pt')
    check=digest(path)
    assert check==json.loads((OUT/'freeze.json').read_text())['checkpoint_sha256']
    model=CourtConditionedSequence.from_checkpoint(path,device)
    parent=RallySequence.from_checkpoint(PARENT,device)
    old=json.loads((RUN/'temporal/cross-match/evaluation.json').read_text())
    # All state tensors and state inference code are unchanged for every possible input.
    for k,v in parent.visual.state_dict().items():
        if not torch.equal(model.visual.state_dict()[k],v):
            raise ValueError(f'State model differs at {k}')
    result={'checkpoint_sha256':check,'model_id':MODEL_ID,'state':old['state'],'state_sources':old['state_sources'],
            'state_identity':{'all_state_tensors_equal':True,'parent_sha256':digest(PARENT)},
            'test_labels_used_for_training_or_selection':False,'spotting':{}}
    for split in ('fresh','old','unseen'):
        dataset=rows(split)
        base=base_scores(parent,dataset,split)
        scores=[]
        for row,logits in zip(dataset,base):
            motion=logit(np.clip(dense_probabilities(model.motion,row['features']),1e-5,1-1e-5))
            scores.append(model.fusion_probabilities(logits,motion))
        rec={'n_clips':len(dataset),'manifest_sha256':digest(SPLITS[split])}
        for tol in (.2,.5,1.):
            rec[str(tol)],pred=metrics.score_rows(dataset,scores,model.inference['threshold'],model.inference['nms_sec'],tol)
        save_json(OUT/(split+'-predictions.json'),pred)
        result['spotting'][split]=rec
        print(split,rec['0.5'],flush=True)
    save_json(OUT/'evaluation.json',result)


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command',choices=['freeze','evaluate'])
    parser.add_argument('--device',default='cuda:0')
    args=parser.parse_args()
    torch.set_num_threads(2)
    (freeze if args.command=='freeze' else evaluate)(args.device)
