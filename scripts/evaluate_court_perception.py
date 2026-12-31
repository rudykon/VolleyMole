"""Replay frozen spatial checkpoints on the eight-model reference's original holdouts."""
import argparse
import collections
import csv
import importlib
import importlib.util
import json
import os
from pathlib import Path
import sys

import cv2
import numpy as np
import torch
from ultralytics.models.yolo.detect.val import DetectionValidator
from ultralytics.models.yolo.pose.val import PoseValidator

from train_court_perception import DATA, ROOT, OUT, MODEL_ID, digest
from volleymole.court_perception import ACTION_NAMES
from volleymole.vball_primitives import preprocess_frames, postprocess_heatmap_output
from volleymole.video import decode, chunks


def read(p):
    return json.loads(p.read_text())


def module_at(path):
    spec = importlib.util.spec_from_file_location(path.stem, path)
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def stats(c):
    tp, fp, fn = [c[key] for key in ("tp","fp","fn")]
    return dict(c) | {"f1":2*tp/max(1,2*tp+fp+fn),"precision":tp/max(1,tp+fp),"recall":tp/max(1,tp+fn)}


def score(c, truth, pred):
    match = bool(truth and pred and np.hypot(truth[0]-pred[0],truth[1]-pred[1]) <= 6)
    c.update(frames=1,tp=int(match),fp=int(bool(pred) and not match),fn=int(bool(truth) and not match))


class View(torch.nn.Module):
    def __init__(self, court, role):
        super().__init__()
        self.court, self.role = court, role
        self.names = dict(enumerate(ACTION_NAMES if role == "action" else ["ball"]))

    def forward(self, x):
        branch = self.court.action if self.role == "action" else self.court.auxiliary
        predictions = branch(self.court.pyramid(x))[0]
        if isinstance(predictions,tuple):
            predictions = predictions[0][:,:5]  # project evaluates box localization
        return predictions


def validate(net, role, device, out, development=False):
    table = {"action": ("action/data.yaml","val" if development else "test"),
             "ball": ("ball/cfg-dev.yaml" if development else "ball/cfg-test.yaml","val"),
             "pose": ("pose/data/pose2.yaml","val" if development else "test")}
    config, split = table[role]
    validator = PoseValidator if role == "pose" else DetectionValidator
    v = validator(args={"task": "pose" if role=="pose" else "detect","mode":"val","rect":True,
                         "split":split,"data":str(DATA/config),"imgsz":640,"batch":8,
                         "device":device,"workers":2,"conf":.001,"iou":.7,"plots":False,
                         "save_json":role=="pose","verbose":False,"project":str(out/"validation"),
                         "name":role+("-dev" if development else "-test"),"exist_ok":True})
    model = net.pose if role=="pose" else View(net,role)
    values = v(model=model)
    result = {"images":v.seen,"metrics":{k:float(x) for k,x in v.metrics.results_dict.items()}}
    if role!="pose":
        result["per_class_ap5095"] = {model.names[int(k)]:float(v.metrics.box.ap[i])
                                       for i,k in enumerate(v.metrics.box.ap_class_index)}
    if role=="pose" and not development:
        sys.path.insert(0,str(DATA/"pose/coco-tools"))
        from pycocotools.coco import COCO
        from pycocotools.cocoeval import COCOeval
        gt = COCO(str(DATA/"pose/coco-keypoints-val2017.json"))
        pred = v.save_dir/"predictions.json"
        ids = [int(Path(p).stem) for p in read(DATA/"pose/holdout2-plan.json")["images"]]
        ev = COCOeval(gt, gt.loadRes(str(pred)), "keypoints")
        ev.params.imgIds = ids
        ev.evaluate(); ev.accumulate(); ev.summarize()
        result["official_oks_ap"] = float(ev.stats[0])
        result["predictions_sha256"] = digest(pred)
        # Verify native reconstruction against deployed weights on forward through identical
        # shared multiscale features. Native validation fuses Conv/BN like the reference.
        example = torch.rand(1,3,384,640,device=device)
        with torch.inference_mode():
            actual = net.pose.model[-1](net.pyramid(example))[0]
            reference = net.pose(example)[0]
            torch.testing.assert_close(actual,reference,rtol=0,atol=0)
    return result


def local(net, split):
    compare = module_at(DATA/"action/compare.py")
    rows = []
    for day,part,mid,truth,basis in compare.clips(split):
        t, frames = compare.clip_frames(compare.src(day,part),mid)
        scores = []
        for batch in chunks(frames,8):
            for row in net.detections(batch,confidence=.075,roles=("actions",)):
                scores.append([max((q["confidence"] for q in row["actions"] if q["class"]==label),default=0.)
                               for label in ("block","spike")])
        pairs = [np.minimum(scores[i],scores[j]) for j in range(len(t)) for i in range(j) if t[j]-t[i]<=.65]
        rows.append({"day":day,"part":part,"mid":mid,"truth":truth,"basis":basis,
                     "paired_conf":dict(zip(["block","spike"],np.max(pairs,0).tolist()))})
    return {"clips":len(rows),"metrics":compare.utility(rows,.4),"rows":rows}


def evaluate_tracks(net, device):
    report = read(DATA/"track/report.json")
    base = ROOT/"runs/retrain-20261201/data/vball-dataset"
    results = {}
    for split, paths in report["scopes"].items():
        counts = collections.Counter()
        for name in paths:
            p = base/name
            with (p.parent.parent/"csv"/(p.stem+"_ball.csv")).open() as f:
                labels = {int(r["Frame"]):r for r in csv.DictReader(f)}
            camera = cv2.VideoCapture(str(p))
            w, h = camera.get(cv2.CAP_PROP_FRAME_WIDTH), camera.get(cv2.CAP_PROP_FRAME_HEIGHT)
            n = int(camera.get(cv2.CAP_PROP_FRAME_COUNT))
            for start in range(0,n-8,9):
                if not all(i in labels for i in range(start,start+9)):
                    for _ in range(9): camera.grab()
                    continue
                frames = []
                for _ in range(9):
                    success, frame = camera.read()
                    if not success: raise RuntimeError("Incomplete sequence: "+name)
                    frames.append(frame)
                gray = torch.as_tensor(np.stack(preprocess_frames(frames))[None],device=device)
                output = net.heatmaps(gray).cpu().numpy()
                for i,(vis,x,y) in enumerate(postprocess_heatmap_output(output)):
                    r=labels[start+i]
                    tx,ty=float(r["X"])*512/w,float(r["Y"])*288/h
                    point = (tx,ty) if int(r["Visibility"]) and 0<=tx<512 and 0<=ty<288 else None
                    score(counts,point,(x,y) if vis else None)
            camera.release()
        results[split] = stats(counts)
        print("tracking",split,results[split],flush=True)
    return results


def combined(net, device):
    lock = DATA/"ball/temperature/test-lock.json"
    reference = read(DATA/"ball/temperature/combined-tracking.json")
    base = ROOT/"runs/retrain-20261201/data/vball-dataset"
    gates = {str(q):collections.Counter() for q in (.25,.65)}
    branch_counts = collections.Counter()
    reference_path = DATA/"ball/temperature"/reference["predictions_file"]
    assert digest(reference_path) == reference["predictions_sha256"]
    reference_points = {(row["source"],row["frame"]):row for row in read(reference_path)}
    branch_names = {"tracking":"vball","actions":"action_ball","auxiliary":"auxiliary"}
    differences = []
    paired = {t:collections.defaultdict(collections.Counter) for t in gates}
    changed_branch = changed_location = 0
    maximum_confidence_difference = collections.Counter()
    maximum_center_distance = collections.Counter()
    for src in read(lock)["source_files"]:
        name = src["path"]; path = base/name
        labels_file = path.parent.parent/"csv"/(path.stem+"_ball.csv")
        assert digest(path)==src["sha256"] and digest(labels_file)==src["label_sha256"]
        with labels_file.open() as f: ann = {int(r["Frame"]):r for r in csv.DictReader(f)}
        processed = 0
        net.reset()
        for batch in chunks(decode(path),9):
            frames = [p.pixels for p in batch]
            predictions = net.predict(frames)
            if len(batch)!=9 or any(p.index not in ann for p in batch):
                continue
            for i,row in enumerate(predictions):
                track = row["track"]
                h,w = frames[i].shape[:2]; r=ann[batch[i].index]
                tx,ty=float(r["X"])*512/w,float(r["Y"])*288/h
                gt = (tx,ty) if int(r["Visibility"]) and 0<=tx<512 and 0<=ty<288 else None
                if track["Visibility"]:
                    branch = "tracking"
                    conf = track["Confidence"]
                    pred = (track["X"]*512/w, track["Y"]*288/h)
                else:
                    balls = [b for b in row["actions"] if b["class"]=="ball" and b["confidence"]>=.25]
                    branch = "actions" if balls else "auxiliary"
                    options = balls or row["auxiliary"]
                    item = max(options,key=lambda v:v["confidence"]) if options else None
                    conf, pred = 0., None
                    if item:
                        u,v,a,b = item["xyxy"]; conf=item["confidence"]; pred=((u+a)*256/w,(v+b)*144/h)
                branch_counts[branch]+=1
                source_row = reference_points[name,batch[i].index]
                baseline = source_row["models"]["final"]
                assert tuple(source_row["truth"] or ()) == tuple(gt or ())
                prior_branch = baseline["branch"]
                current_branch = branch_names[branch]
                branch_diff = current_branch != prior_branch
                position_diff = ((pred is None) != (baseline["point"] is None) or
                                 (pred is not None and baseline["point"] is not None
                                  and np.max(np.abs(np.array(pred)-baseline["point"])) > .01))
                changed_branch += branch_diff
                changed_location += bool(position_diff)
                if not branch_diff:
                    difference = abs(baseline["confidence"]-conf)
                    maximum_confidence_difference[current_branch] = max(maximum_confidence_difference[current_branch], difference)
                    if pred is not None and baseline["point"] is not None:
                        distance = float(np.linalg.norm(np.array(pred)-baseline["point"]))
                        maximum_center_distance[current_branch] = max(maximum_center_distance[current_branch], distance)
                changed_at = []
                for gate, counts in gates.items():
                    proposed = None if current_branch=="auxiliary" and conf<float(gate) else pred
                    archived = None if prior_branch=="auxiliary" and baseline["confidence"]<float(gate) else baseline["point"]
                    score(counts,gt,proposed)
                    earlier,now=collections.Counter(),collections.Counter()
                    score(earlier,gt,archived); score(now,gt,proposed)
                    paired[gate][current_branch].update(now)
                    if earlier != now: changed_at.append(gate)
                if changed_at or branch_diff or position_diff:
                    differences.append(dict(source=name,frame=batch[i].index,source_pts=batch[i].pts,
                        reference=baseline,candidate=dict(branch=current_branch,point=pred,confidence=conf),
                        outcome_changed_at=changed_at))
            processed += len(batch)
        assert processed==reference["video_frames"][name],(name,processed)
        print("combined",name,processed,flush=True)
    return {"source_lock_sha256":digest(lock),"video_count":len(reference["video_frames"]),
            "gates":{k:stats(v) for k,v in gates.items()},"branches":dict(branch_counts),
            "reference_predictions_sha256":digest(reference_path),
            "branch_gate_metrics":{t:{b:stats(c) for b,c in bins.items()} for t,bins in paired.items()},
            "changed_branch":changed_branch,"point_shift_over_0_01px":changed_location,
            "production_entry":"net.predict on all source frames in consecutive groups of nine",
            "max_confidence_difference_same_branch": dict(maximum_confidence_difference),
            "max_center_distance_same_branch": dict(maximum_center_distance),
            "different_frames":differences}


@torch.inference_mode()
def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("role",choices=["pose","boxes","track","combined","dev","merge"])
    parser.add_argument("--checkpoint",type=Path,default=OUT/(MODEL_ID+".pt"))
    parser.add_argument("--out",type=Path,default=OUT)
    parser.add_argument("--class-path",default="volleymole.court_perception:CourtPerception")
    parser.add_argument("--paired-pose-report",type=Path,
                        help="Use the independent same-device replay for official OKS and its prediction fingerprint")
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args(); args.checkpoint=args.checkpoint.resolve(); out=args.out; out.mkdir(exist_ok=True,parents=True)
    torch.set_num_threads(2); cv2.setNumThreads(1)
    os.environ["PATH"]=str(ROOT/".local/tools/ffmpeg")+os.pathsep+os.environ["PATH"]
    stage=args.role
    info={"checkpoint_sha256":digest(args.checkpoint),"checkpoint":str(args.checkpoint.relative_to(ROOT)),
          "test_labels_used_for_training_or_selection":False}
    if stage=="merge":
        module_path = args.class_path.split(":")[0].replace(".", "/")
        info["runtime_source_sha256"] = {
            "common":digest(ROOT/"src/volleymole/court_perception.py"),
            "model":digest(ROOT/("src/"+module_path+".py")),
            "routed_experts":digest(ROOT/"src/volleymole/court_perception_routed.py"),
            "tracking_primitives":digest(ROOT/"src/volleymole/vball_primitives.py"),
            "source_decode":digest(ROOT/"src/volleymole/video.py")}
        info["evaluator_sha256"] = digest(Path(__file__))
        info["reference_split_sha256"] = {k:digest(DATA/p) for k,p in {
            "tracking":"track/report.json", "ball_boxes":"ball/split-lock.json",
            "combined":"ball/temperature/test-lock.json", "public_actions":"action/test-manifest.json",
            "local_training_inventory":"action/home_data.json","pose":"pose/holdout2-plan.json"
        }.items()}
        for k in ["pose","boxes","combined","track"]:
            row=read(out/(k+"-scores.json"))
            assert row["checkpoint_sha256"]==info["checkpoint_sha256"]
            info.update(row)
        if args.paired_pose_report:
            paired=read(args.paired_pose_report)
            if (paired['checkpoint_sha256'] != info['checkpoint_sha256'] or
                    paired['n'] != info['pose']['images'] or
                    paired['split_sha256'] != info['reference_split_sha256']['pose']):
                raise ValueError('Pose replay does not refer to the same candidate and held-out data')
            info['pose'].update(official_oks_ap=paired['candidate']['metrics']['AP'],
                                predictions_sha256=paired['candidate']['predictions_sha256'],
                                paired_replay_sha256=digest(args.paired_pose_report),
                                paired_replay_device=paired['evaluation_device'])
        (out/"evidence.json").write_text(json.dumps(info,indent=2))
        return
    mod,klass=args.class_path.split(":")
    net=getattr(importlib.import_module(mod),klass).from_checkpoint(args.checkpoint,args.device)
    if stage=="pose":
        info["pose"]=validate(net,"pose",args.device,out)
    elif stage=="boxes":
        info["action"]=validate(net,"action",args.device,out)
        info["ball"]=validate(net,"ball",args.device,out)
        info["local_action"]=local(net,"test")
    elif stage=="dev":
        info["action_dev"]=validate(net,"action",args.device,out,True)
        info["ball_dev"]=validate(net,"ball",args.device,out,True)
        info["local_action_dev"]=local(net,"dev")
    elif stage=="track":
        info["tracking"]=evaluate_tracks(net,args.device)
    elif stage=="combined":
        info["combined"]=combined(net,args.device)
    (out/(stage+"-scores.json")).write_text(json.dumps(info,indent=2,allow_nan=False))


if __name__=="__main__":
    main()
