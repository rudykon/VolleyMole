"""Cache high-rate features for the cross-task sequence student in independent GPU shards."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
import torch

from volleymole.court_perception import CourtPerception, MODEL_ID
from volleymole.court_temporal_features import encode_court_motion


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/consolidate-models'
SPLITS = {'train': ROOT/'runs/retrain-20261201/data/vnl/prepared/train144/manifest.json',
          'dev': ROOT/'runs/retrain-20261201/data/vnl/prepared/val18/manifest.json',
          'fresh': ROOT/'runs/optimize-models/temporal/new-test/manifest.json',
          'old': ROOT/'data/public_benchmarks/volleyball/vnl_stes/prepared/test_final_sealed/manifest.json',
          'unseen': RUN/'temporal/unseen-test/manifest.json'}


def load_rgb_source(path):
    data = path.read_bytes()
    return (path.name, hashlib.sha256(data).hexdigest(),
            cv2.imdecode(np.frombuffer(data, dtype=np.uint8), cv2.IMREAD_COLOR))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--device',required=True)
    parser.add_argument('--shard',type=int,required=True)
    parser.add_argument('--shards',type=int,default=4)
    args=parser.parse_args()
    if not 0<=args.shard<args.shards:
        parser.error('Invalid shard')
    torch.set_num_threads(2)
    cv2.setNumThreads(1)
    model=CourtPerception.from_checkpoint(RUN/'spatial'/(MODEL_ID+'.pt'),args.device)
    dest=RUN/'cross-task'/'features'
    dest.mkdir(parents=True,exist_ok=True)
    with ThreadPoolExecutor(4) as pool:
        for split,manifest in SPLITS.items():
            samples=json.loads(manifest.read_text())['samples']
            for i,sample in enumerate(samples):
                if i%args.shards!=args.shard:
                    continue
                key=sample['source_frame_hash_manifest_sha256']
                target=dest/(key+'.npy')
                if target.is_file():
                    continue
                paths=sorted((manifest.parent/sample['frame_directory']).glob('*.jpg'))
                images=list(pool.map(load_rgb_source,paths))
                got=hashlib.sha256(''.join(f'{name} {sha}\n' for name,sha,_ in images).encode()).hexdigest()
                if got!=key or len(images)!=sample['frames']:
                    raise ValueError(f'Frame identity changed: {sample["video"]}')
                features=encode_court_motion(model,[im for _,_,im in images])
                tmp=target.with_suffix('.tmp')
                with tmp.open('wb') as f:
                    np.save(f,features,allow_pickle=False)
                tmp.replace(target)
                print(split,i,sample['video'],features.shape,flush=True)


if __name__=='__main__':
    main()
