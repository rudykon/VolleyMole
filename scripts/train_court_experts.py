"""Fit task-specific continuations on the shared court backbone using training images only."""
import argparse
import json
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import DataLoader
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import v8DetectionLoss

from train_court_perception import BUNDLE, Images, OUT as BASE, collate, digest, examples
from volleymole.common import save_json
from volleymole.court_experts import BoxExpert, CourtExperts, MODEL_ID
from volleymole.court_perception import CourtPerception, MODEL_ID as BASE_ID


OUT = BASE.parent / 'experts'


def teacher_for(role):
    return YOLO(str(BUNDLE / (role + '.pt'))).model.eval()


def share_maps(base, inputs):
    # Identical P2 and final FPN maps to CourtExperts.pyramid at deployment.
    return CourtExperts.pyramid(base, inputs)


def train(args):
    torch.manual_seed(5219)
    random.seed(5219)
    np.random.seed(5219)
    teacher = teacher_for(args.role).to(args.device)
    teacher.args = get_cfg()
    lossfn = v8DetectionLoss(teacher)
    raw_bce = lossfn.bce
    base = CourtPerception.from_checkpoint(BASE / (BASE_ID + '.pt'), args.device)
    model = BoxExpert(teacher.yaml, args.role == 'ball').to(args.device).eval()
    for new, old in zip(model.tail, list(teacher.model)[3:], strict=True):
        new.load_state_dict(old.state_dict())
    samples = examples(args.role)
    loader = DataLoader(Images(samples, args.role, 640), batch_size=args.batch,
                        shuffle=True, num_workers=3, persistent_workers=True,
                        collate_fn=collate, pin_memory=True, drop_last=True)
    old_prefix = teacher.model[:3]
    with torch.no_grad():
        # A supervised linear initialization on exact, unaugmented feature positions.
        gram = torch.zeros(385, 385, device=args.device)
        cross = torch.zeros(385, 32, device=args.device)
        for i, (images, _, _) in enumerate(loader):
            x = images.to(args.device).float() / 255
            features = base.pose.model[:3](x)
            target = old_prefix(x)
            source = features.permute(0, 2, 3, 1).reshape(-1, 384)
            truth = target.permute(0, 2, 3, 1).reshape(-1, 32)
            ids = torch.randint(len(source), (3072,), device=args.device)
            design = F.pad(source[ids], (0, 1), value=1)
            gram.add_(design.T @ design)
            cross.add_(design.T @ truth[ids])
            if i == 31:
                break
        coefficients = torch.linalg.solve(gram + .01 * torch.eye(385, device=args.device), cross)
        model.direct.weight.copy_(coefficients[:-1].T[:, :, None, None])
        model.direct.bias.copy_(coefficients[-1])
        torch.nn.init.zeros_(model.bridge[-1].weight)
        torch.nn.init.zeros_(model.bridge[-1].bias)
    optimizer = torch.optim.AdamW([
        {'params': [*model.bridge.parameters(), *model.direct.parameters(), *model.context.parameters()],
         'lr': .001}, {'params': model.tail.parameters(), 'lr': .00008}], weight_decay=.0001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=args.epochs * len(loader), eta_min=.000015)
    history = []
    for epoch in range(args.epochs):
        losses = []
        for images, gt, masks in loader:
            x = images.to(args.device).float().div_(255)
            with torch.no_grad(), torch.autocast('cuda', dtype=torch.float16):
                maps = share_maps(base, x)
                raw = teacher(x)[1]
                old = old_prefix(x).float()
            with torch.autocast('cuda', dtype=torch.bfloat16):
                latent = model.boundary(maps.p2.float(), maps[0].float())
                _, pred = model.suffix(latent)
            gt = {k: v.to(args.device) for k, v in gt.items()}
            masks = masks.to(args.device)
            lossfn.bce = lambda a,b: raw_bce(a,b)*masks[:,None,:]
            pred = {k: (v.float() if isinstance(v,torch.Tensor) else v) for k,v in pred.items()}
            sup = lossfn.loss(pred,gt)[0].sum()/len(x)
            p = raw['scores'].float().sigmoid()
            # Both visible and difficult near-threshold objects contribute.
            w = p.amax(1,keepdim=True) + .002
            cls = (F.binary_cross_entropy_with_logits(pred['scores'],p,reduction='none')*w).sum()/(w.sum()*p.shape[1])
            box = (F.smooth_l1_loss(pred['boxes'],raw['boxes'].float(),reduction='none')*w).sum()/(w.sum()*pred['boxes'].shape[1])
            scales = old.square().mean((0,2,3),keepdim=True).sqrt().clamp_min(.1)
            match = F.smooth_l1_loss(latent.float()/scales, old/scales)
            loss = sup + 3*cls + box + 1.5*match
            optimizer.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(),6.)
            optimizer.step()
            scheduler.step()
            losses.append([float(v.detach()) for v in (sup,cls,box,match)])
        history.append(np.mean(losses,axis=0).tolist())
        print(args.role, epoch+1, history[-1], flush=True)
    target = OUT / (args.role + '-expert.pt')
    torch.save({'yaml': teacher.yaml, 'weights': model.cpu().state_dict()}, target)
    save_json(OUT / (args.role+'-train.json'), {'seed':5219,'epochs':args.epochs,
              'images':len(samples),'history':history,'artifact_sha256':digest(target),
              'train_images':[str(p) for p,_ in samples]})


def build():
    base = torch.load(BASE/(BASE_ID+'.pt'),weights_only=True,map_location='cpu')
    experts = {r:torch.load(OUT/(r+'-expert.pt'),weights_only=True,map_location='cpu')
               for r in ('ball','action')}
    configs = {'pose':base['pose_config'], **{r:m['yaml'] for r,m in experts.items()}}
    record = {k:v for k,v in base['state_dict'].items() if k.startswith(('pose.','tracking.'))}
    for role, name in [('action','action'),('ball','auxiliary')]:
        record.update({name+'.'+k:v for k,v in experts[role]['weights'].items()})
    net = CourtExperts(configs)
    net.load_state_dict(record,strict=True)
    dest = OUT/(MODEL_ID+'.pt')
    torch.save({'architecture':MODEL_ID,'configs':configs,'state_dict':record},dest)
    save_json(OUT/'freeze.json',{'model_id':MODEL_ID,'checkpoint_sha256':digest(dest),
              'bytes':dest.stat().st_size,'test_labels_used_for_training_or_selection':False})


if __name__ == '__main__':
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('role',choices=['ball','action','build'])
    parser.add_argument('--device',default='cuda:0')
    parser.add_argument('--batch',type=int,default=8)
    parser.add_argument('--epochs',type=int,default=10)
    args=parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    cv2.setNumThreads(1)
    torch.set_num_threads(2)
    build() if args.role=='build' else train(args)
