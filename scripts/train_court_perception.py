"""Train shared YOLO26x detection readouts and transfer the nine-frame heatmap readout."""
import argparse
import hashlib
import importlib.util
import json
import os
from pathlib import Path
import random

import cv2
import numpy as np
import torch
from torch.nn import functional as F
from torch.utils.data import Dataset, DataLoader
from ultralytics import YOLO
from ultralytics.cfg import get_cfg
from ultralytics.utils.loss import v8DetectionLoss

from volleymole.court_perception import CourtPerception, MODEL_ID

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "runs/optimize-models"
OUT = ROOT / "runs/consolidate-models/spatial"
BUNDLE = DATA / "bundle"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def save_json(name, data):
    (OUT/name).write_text(json.dumps(data, indent=2, ensure_ascii=False, allow_nan=False))


def tracking_weights(model):
    try:
        from onnx import onnx_ml_pb2 as wire
    except ImportError:
        candidates = (Path.home()/".cache/uv/archive-v0").glob("*/onnx/onnx_ml_pb2.py")
        spec = importlib.util.spec_from_file_location("wire", next(candidates))
        wire = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(wire)
    graph = wire.ModelProto.FromString((BUNDLE/"vball.onnx").read_bytes()).graph
    params = {p.name: torch.from_numpy(np.frombuffer(p.raw_data, np.float32).copy().reshape(p.dims))
              for p in graph.initializer if p.data_type == 1}
    convs = [n for n in graph.node if n.op_type == "Conv"]
    assert len(convs) == 13
    consumers = {n.input[0]: n for n in graph.node if n.input}
    net = model.tracking
    for block, depth, point in zip(net.blocks, convs[::2], convs[1::2]):
        bias = consumers[point.output[0]]
        scale = consumers[consumers[bias.output[0]].output[0]]
        shift = consumers[scale.output[0]]
        assert (bias.op_type, scale.op_type, shift.op_type) == ("Add", "Mul", "Add")
        block.depthwise.weight.copy_(params[depth.input[1]])
        block.pointwise.weight.copy_(params[point.input[1]])
        block.pointwise.bias.copy_(params[bias.input[1]].flatten())
        block.scale.copy_(params[scale.input[1]])
        block.offset.copy_(params[shift.input[1]])
    point = convs[-1]
    net.logits.weight.copy_(params[point.input[1]])
    net.logits.bias.copy_(params[consumers[point.output[0]].input[1]].flatten())
    net.calibration.copy_(torch.stack([-params["functional_1/motion_prompt_layer_1/Neg_7:0"],
                                      params["functional_1/motion_prompt_layer_1/mul_23:0"],
                                      params["support_mix"], params["support_base"], params["shift"]]))
    # The 96 filters span the 3x3 grayscale patches. Compute a minimum-norm readout of
    # four pixel phases from the shared stem to preserve fine temporal detail.
    basis = model.pose.model[0].conv.weight.double().sum(1).flatten(1)
    desired = torch.eye(9, dtype=torch.float64)[[4,5,7,8]]
    readout = torch.linalg.lstsq(basis.T, desired.T, driver="gelsd").solution.T
    torch.testing.assert_close(readout @ basis, desired)
    net.readout.weight.copy_(readout.float()[:, :, None, None])


def initial():
    pose = YOLO(str(BUNDLE/"person.pt")).model.eval()
    model = CourtPerception(pose.yaml)
    model.pose.load_state_dict(pose.state_dict())
    with torch.no_grad():
        tracking_weights(model)
    return model.eval(), pose.yaml


def examples(role):
    images = []
    if role == "action":
        folder = DATA/"action/dataset/images/train"
        paths = sorted(p for p in folder.glob("*.jpg") if p.name.split("_")[0] in
                       {"graz2","graz3","graz4","ball","home","idle","vnl"})
        images.extend((p, folder.parent.parent/"labels/train"/(p.stem+".txt")) for p in paths)
    else:
        for group in ["train", "expanded-native", "points"]:
            base = DATA/"ball/data"/group
            for p in sorted((base/"images").glob("*.jpg")):
                # The independent localization holdout contains some author train clips.
                # Keep the separately curated box dataset and exclude all author video frames.
                if group == "points":
                    continue
                images.append((p, base/"labels"/(p.stem+".txt")))
    unique = {}
    for p, label in images:
        unique.setdefault(digest(p), (p, label))
    return list(unique.values())


class Images(Dataset):
    def __init__(self, paths, role, size):
        self.paths, self.role, self.size = paths, role, size

    def __len__(self):
        return len(self.paths)

    def __getitem__(self, index):
        path, label = self.paths[index]
        im = cv2.imread(str(path))
        h, w = im.shape[:2]
        scale = self.size / max(h, w)
        nh, nw = round(h*scale), round(w*scale)
        im = cv2.resize(im, (nw, nh))
        y, x = (self.size-nh)//2, (self.size-nw)//2
        canvas = np.full((self.size, self.size, 3), 114, np.uint8)
        canvas[y:y+nh, x:x+nw] = im[:, :, ::-1]
        rows = []
        for line in label.read_text().splitlines():
            a = [float(v) for v in line.split()]
            if len(a)>5:
                polygon = np.array(a[1:]).reshape(-1,2)
                low, high = polygon.min(0), polygon.max(0)
                a = [a[0], *((low+high)/2), *(high-low)]
            cls, cx, cy, bw, bh = a
            rows.append([cls, (cx*nw+x)/self.size, (cy*nh+y)/self.size, bw*nw/self.size, bh*nh/self.size])
        gt = torch.tensor(rows, dtype=torch.float32).reshape(-1,5)
        if random.random() < .5:
            canvas = np.ascontiguousarray(canvas[:, ::-1])
            gt[:,1] = 1 - gt[:,1]
        mask = torch.ones(1 if self.role == "ball" else 6)
        if self.role == "action":
            prefix = path.name.split("_")[0]
            mask.zero_()
            if prefix.startswith("graz"):
                mask[1:] = 1
            elif prefix == "ball":
                mask[0] = 1
            elif prefix == "idle":
                mask[[1,4]] = 1
            else:
                mask[gt[:,0].long()] = 1
        return torch.from_numpy(canvas).permute(2,0,1), gt, mask


def collate(batch):
    x, truth, mask = zip(*batch)
    labels = torch.cat(truth)
    return (torch.stack(x), {"batch_idx": torch.cat([torch.full((len(y),),i) for i,y in enumerate(truth)]),
                             "cls": labels[:, :1], "bboxes": labels[:, 1:]}, torch.stack(mask))


def train(args):
    role = args.role
    torch.manual_seed(139); random.seed(139)
    model, _ = initial()
    teacher = YOLO(str(BUNDLE/(role+".pt"))).model.eval().to(args.device)
    model.to(args.device)
    branch = model.action if role == "action" else model.auxiliary
    branch.head.load_state_dict(teacher.model[-1].state_dict())
    branch.train()
    teacher.args = get_cfg()
    lossfn = v8DetectionLoss(teacher)
    base_bce = lossfn.bce
    paths = examples(role)
    images = Images(paths, role, args.size)
    loader = DataLoader(images, batch_size=args.batch, shuffle=True, num_workers=4, collate_fn=collate,
                        drop_last=True, pin_memory=True, persistent_workers=True)
    save_json(role+"-training-sources.json", {"rows":[str(p.relative_to(ROOT)) for p,l in paths],
                                              "input_hashes":[digest(p) for p,l in paths]})
    optim = torch.optim.AdamW([{"params":branch.adapters.parameters(),"lr":.0014},
                               {"params":branch.head.parameters(),"lr":.0003}], weight_decay=.0001)
    policy = torch.optim.lr_scheduler.CosineAnnealingLR(optim, T_max=args.epochs*len(loader), eta_min=.00006)
    history = []
    for epoch in range(args.epochs):
        totals = []
        for x, gt, mask in loader:
            x = x.to(args.device,non_blocking=True).float().div_(255)
            gt = {k:v.to(args.device) for k,v in gt.items()}
            mask = mask.to(args.device)
            with torch.no_grad(), torch.autocast("cuda",dtype=torch.float16):
                fs = model.pyramid(x)
                raw = teacher(x)[1]
            with torch.autocast("cuda",dtype=torch.bfloat16):
                adapted = branch.features([v.float() for v in fs])
                pred = branch.head.forward_head(adapted, **branch.head.one2many)
            pred = {k:(v.float() if isinstance(v,torch.Tensor) else v) for k,v in pred.items()}
            lossfn.bce = lambda scores,target: base_bce(scores,target)*mask[:,None,:]
            sup = lossfn.loss(pred,gt)[0].sum()/len(x)
            w = raw["scores"].float().sigmoid().amax(1,keepdim=True)
            weight = .002 + w
            p = raw["scores"].float().sigmoid()
            student_scores = pred["scores"]
            soft = F.binary_cross_entropy_with_logits(student_scores,p,reduction="none")
            cls = (weight*soft).sum()/(weight.sum()*p.shape[1])
            b = raw["boxes"].float()
            box = (F.smooth_l1_loss(pred["boxes"],b,reduction="none")*weight).sum()/(weight.sum()*b.shape[1])
            features = sum(F.smooth_l1_loss(v.float(),t.float()) for v,t in zip(adapted,raw["feats"]))/3
            loss = sup + 2.0*cls + .8*box + 1.3*features
            optim.zero_grad(set_to_none=True)
            loss.backward()
            torch.nn.utils.clip_grad_norm_(branch.parameters(), 8.)
            optim.step(); policy.step()
            totals.append([float(t.detach()) for t in (loss,sup,cls,box,features)])
        row = np.mean(totals,axis=0).tolist();history.append(row)
        print(role, epoch+1, row, flush=True)
        torch.save(branch.cpu().state_dict(), OUT/(role+"-head.pt"))
        branch.to(args.device)
    save_json(role+"-training.json", {"epochs":args.epochs,"steps":args.epochs*len(loader),"images":len(images),
                                      "training_losses":history,"seed":139,"size":args.size})


def build():
    model, config = initial()
    for role, branch in [("action",model.action),("ball",model.auxiliary)]:
        branch.load_state_dict(torch.load(OUT/(role+"-head.pt"), map_location="cpu",weights_only=True))
    state = model.state_dict()
    # Preserve the already-FP16 backbone exactly and retain FP32 temporal readout precision.
    for key in list(state):
        if key.startswith("pose.") and state[key].is_floating_point():
            state[key] = state[key].half()
    target = OUT/(MODEL_ID+".pt")
    torch.save({"architecture":MODEL_ID,"pose_config":config,"state_dict":state}, target)
    save_json("freeze.json", {"checkpoint_sha256":digest(target),"bytes":target.stat().st_size,
                              "test_labels_used_for_training_or_selection":False,
                              "build_input_sha256":{k:digest(p) for k,p in
                                [("pose",BUNDLE/"person.pt"),("tracking",BUNDLE/"vball.onnx"),
                                 ("action_head",OUT/"action-head.pt"),("ball_head",OUT/"ball-head.pt")]},
                              "parameters":{name:sum(p.numel() for p in layer.parameters()) for name,layer in
                                [("shared_pose_backbone_and_pose_head",model.pose),("tracking_readout",model.tracking),
                                 ("action_readout",model.action),("fallback_readout",model.auxiliary)]}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=["action","ball","build"])
    parser.add_argument("--device",default="cuda:0")
    parser.add_argument("--epochs",type=int,default=8)
    parser.add_argument("--batch",type=int,default=8)
    parser.add_argument("--size",type=int,default=640)
    args = parser.parse_args()
    OUT.mkdir(parents=True,exist_ok=True)
    torch.set_num_threads(2); cv2.setNumThreads(1)
    if args.role == "build":
        build()
    else:
        train(args)


if __name__ == "__main__":
    main()
