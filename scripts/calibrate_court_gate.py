"""Select the action-to-auxiliary ball handoff on complete, disjoint development clips."""
import argparse
import collections
import csv
import json
import os
from pathlib import Path

import numpy as np
import torch

from evaluate_court_perception import DATA, ROOT, digest, read, score, stats
from volleymole.court_perception_routed import MODEL_ID, RoutedCourtPerception
from volleymole.vball_primitives import preprocess_frames, postprocess_heatmap_output
from volleymole.video import decode, chunks


@torch.inference_mode()
def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--device",default="cuda:0")
    args=parser.parse_args()
    torch.set_num_threads(2)
    os.environ["PATH"]=str(ROOT/".local/tools/ffmpeg")+os.pathsep+os.environ["PATH"]
    directory=ROOT/"runs/consolidate-models/spatial-routed"
    source=directory/(MODEL_ID+".pt")
    inputs=ROOT/"runs/retrain-20261201/data/vball-dataset"
    development=read(DATA/"ball/fallback-development.json")["clips"]
    heldout={v["path"] for v in read(DATA/"ball/temperature/test-lock.json")["source_files"]}
    assert not set(development) & heldout
    tracker_tests=set().union(*map(set,read(DATA/"track/report.json")["scopes"].values()))
    assert not set(development)&tracker_tests
    net=RoutedCourtPerception.from_checkpoint(source,args.device)
    thresholds=[.25,.35,.5,.65,.8,.9,.98]
    bins={(q,g):collections.Counter() for q in thresholds for g in (.25,.65)}
    for name in development:
        p=inputs/name
        with (p.parent.parent/"csv"/(p.stem+"_ball.csv")).open() as f:
            ann={int(r["Frame"]):r for r in csv.DictReader(f)}
        for packets in chunks(decode(p),9):
            if len(packets)!=9 or any(k.index not in ann for k in packets):continue
            frames=[k.pixels for k in packets]
            gray=torch.as_tensor(np.stack(preprocess_frames(frames))[None],device=args.device)
            primary=postprocess_heatmap_output(net.heatmaps(gray).cpu().numpy())
            missing=[i for i,(visible,x,y) in enumerate(primary) if not visible]
            forced=net.detections([frames[i] for i in missing],roles=("actions","auxiliary"))
            mapping=dict(zip(missing,forced))
            for i,(visible,x,y) in enumerate(primary):
                h,w=frames[i].shape[:2]; r=ann[packets[i].index]
                tx,ty=float(r["X"])*512/w,float(r["Y"])*288/h
                gt=(tx,ty) if int(r["Visibility"]) and 0<=tx<512 and 0<=ty<288 else None
                if visible:
                    point=(int(x*w/512)*512/w,int(y*h/288)*288/h)
                    for c in bins.values():score(c,gt,point)
                    continue
                detections=mapping[i]
                action=max((a for a in detections["actions"] if a["class"]=="ball"),
                           key=lambda a:a["confidence"],default=None)
                aux=max(detections["auxiliary"],key=lambda a:a["confidence"],default=None)
                for (q,g),c in bins.items():
                    item=action if action is not None and action["confidence"]>=q else aux
                    out=None
                    if item is not None and (item is not aux or item["confidence"]>=g):
                        u,v,a,b=item["xyxy"];out=((u+a)*256/w,(v+b)*144/h)
                    score(c,gt,out)
        print(name,flush=True)
    results={str(q):{str(g):stats(bins[q,g]) for g in (.25,.65)} for q in thresholds}
    # Maximize the worst F1 gain across existing auxiliary operating points; ties remain closest to current .25.
    criterion=lambda q:(min(results[str(q)][str(g)]["f1"]-results["0.25"][str(g)]["f1"] for g in (.25,.65)),
                        sum(results[str(q)][str(g)]["f1"] for g in (.25,.65)), -q)
    chosen=max(thresholds,key=criterion)
    result={"checkpoint_sha256":digest(source),"development_clips":development,
            "source_hashes":{name:digest(inputs/name) for name in development},
            "test_labels_used_for_training_or_selection":False,"action_ball_threshold":chosen,"trials":results}
    (directory/"gate-development.json").write_text(json.dumps(result,indent=2))
    if chosen!=.25:
        out=directory.parent/"spatial-routed-calibrated";out.mkdir(exist_ok=True)
        checkpoint=torch.load(source,map_location="cpu",weights_only=True)
        checkpoint["action_ball_threshold"]=chosen
        path=out/(MODEL_ID+".pt")
        torch.save(checkpoint,path)
        metadata=read(directory/"freeze.json")
        metadata.update({"checkpoint_sha256":digest(path),"bytes":path.stat().st_size,
                         "source_checkpoint_sha256":digest(source),"development_selection_sha256":digest(directory/"gate-development.json"),
                         "action_ball_threshold":chosen})
        (out/"freeze.json").write_text(json.dumps(metadata,indent=2))
    print("selected",chosen,{k:{g:r['f1'] for g,r in v.items()} for k,v in results.items()},flush=True)


if __name__=="__main__":
    main()
