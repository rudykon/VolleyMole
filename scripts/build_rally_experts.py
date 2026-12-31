#!/usr/bin/env python3
"""Factor the two existing visual stems into a learned shared 4x4 RGB patch dictionary."""
from __future__ import annotations

import argparse
from collections import OrderedDict
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import sys

import torch
from torch.nn import functional as F
from transformers import VideoMAEForVideoClassification, VideoMAEImageProcessor

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0,str(ROOT/'src'))
from volleymole.action_spotting import CLASSES, FrozenRGB, file_hash
from volleymole.rally_experts import (EVENT_STEM, MODEL_ID, STATE_LABELS, STATE_STEM, RallyExperts,
                                     SharedPatchBasis, pack_weights, tensor_hash)


def save_json(path, value):
    temp = path.with_suffix('.part.json')
    temp.write_text(json.dumps(value, indent=2, ensure_ascii=False)+'\n')
    temp.replace(path)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--state',required=True,type=Path)
    parser.add_argument('--event-encoder',required=True,type=Path)
    parser.add_argument('--event-head',required=True,type=Path)
    parser.add_argument('--output',required=True,type=Path)
    args = parser.parse_args()
    torch.set_num_threads(2)
    torch.manual_seed(4301)
    reference = VideoMAEForVideoClassification.from_pretrained(args.state,local_files_only=True).eval()
    processor = VideoMAEImageProcessor.from_pretrained(args.state,local_files_only=True)
    event = FrozenRGB(args.event_encoder).eval()
    head = torch.load(args.event_head,weights_only=True,map_location='cpu')
    manifest = json.loads(args.event_head.with_suffix('.manifest.json').read_text())
    hashes = {'state':file_hash(args.state/'model.safetensors'), 'event_encoder':file_hash(args.event_encoder),
              'event_head':file_hash(args.event_head)}
    if manifest['checkpoint_sha256'] != hashes['event_head'] or manifest['backbone_sha256'] != hashes['event_encoder']:
        raise ValueError('Action weights differ from their original training manifest')
    state_weights = dict(reference.state_dict())
    event_weights = dict(event.state_dict())
    state = state_weights.pop(STATE_STEM)
    stem = event_weights.pop(EVENT_STEM)
    basis = SharedPatchBasis.factor(state,stem)
    corrections = {}
    for task, original in [('state',state),('event',stem)]:
        restored = basis.native_kernel(task)
        mask = restored.view(torch.int32).reshape(-1) != original.contiguous().view(torch.int32).reshape(-1)
        ix = mask.nonzero().flatten()
        corrections[task] = {'indices':ix, 'values':original.reshape(-1)[ix]}
        restored.view(-1)[ix] = original.reshape(-1)[ix]
        if tensor_hash(restored) != tensor_hash(original):
            raise RuntimeError(f'Cannot exactly fold {task} factors')
    # The stored expert tails contain no copies of either input convolution.
    with ThreadPoolExecutor(3) as pool:
        packed = dict(zip(('state','event','head'),pool.map(pack_weights,(state_weights,event_weights,head))))
    record = {'format_version':1, 'model_id':MODEL_ID, 'event_labels':list(CLASSES),'state_labels':list(STATE_LABELS),
              'visual_config':reference.config.to_dict(), 'processor':processor.to_dict(), 'inference':manifest['inference'],
              'tails':packed, 'shared_patch':dict(basis.state_dict()), 'corrections':corrections,
              'source_sha256':hashes, 'stem_sha256':{'state':tensor_hash(state),'event':tensor_hash(stem)}}
    args.output.parent.mkdir(exist_ok=True,parents=True)
    temp = args.output.with_suffix('.building.pt')
    torch.save(record,temp)
    model = RallyExperts.from_checkpoint(temp)
    restored = [model.state_expert.state_dict(),model.event_encoder.state_dict(),model.event_head.state_dict()]
    originals = [reference.state_dict(),event.state_dict(),head]
    for old,new in zip(originals,restored,strict=True):
        if old.keys()!=new.keys() or any(tensor_hash(v)!=tensor_hash(new[k]) for k,v in old.items()):
            raise RuntimeError('Decoded expert tensors differ from original tensor bytes')
    sizes = {k:p.stat().st_size for k,p in [('state',args.state/'model.safetensors'),('event_encoder',args.event_encoder),('event_head',args.event_head)]}
    explicit = {}
    for i,shape in enumerate([(2,3,4,32,32),(2,3,32,30),(1,3,31,35)]):
        x = torch.randn(shape,dtype=torch.float64)
        if len(shape)==5:
            native = F.conv3d(x,state.double(),reference.state_dict()[STATE_STEM.replace('weight','bias')].double(),stride=(2,16,16))
            projected = basis.explicit_state(x,reference.state_dict()[STATE_STEM.replace('weight','bias')])
        else:
            native = F.conv2d(x,stem.double(),stride=2,padding=3)
            projected = basis.explicit_event(x)
        error = float((native-projected).abs().max())
        if error>1e-10:
            raise RuntimeError(f'Explicit patch responses differ by {error}')
        explicit[str(shape)] = error
    temp.replace(args.output)
    report = {'model_id':MODEL_ID, 'checkpoint_sha256':file_hash(args.output), 'source_weights':hashes,
              'input_files':{'state':str(args.state),'event_encoder':str(args.event_encoder),'event_head':str(args.event_head)},
              'source_code_sha256':{'builder':file_hash(Path(__file__)), 'loader':file_hash(ROOT/'src/volleymole/rally_experts.py')},
              'source_bytes':sizes, 'checkpoint_bytes':args.output.stat().st_size,
              'source_tensor_bytes_verified':{'state':len(originals[0]),'event_encoder':len(originals[1]),'event_head':len(originals[2])},
              'algebra':'Shared complete 48x48 eigenbasis of equally normalized state/event 4x4 RGB kernel covariances. Disjoint 4-pixel tiles for state; overlapping 2-pixel-stride lattice for event. Native convolution weights exactly reconstructed for deployment.',
              'shared_basis_parameters':int(basis.basis.numel()), 'orthogonality_max_abs_error':float((basis.basis@basis.basis.T-torch.eye(48)).abs().max()),
              'explicit_double_convolution_max_error':explicit,'fold_roundoff_corrections':{k:len(v['indices']) for k,v in corrections.items()},
              'deep_backbones':['VideoMAE Base','ResNet18'], 'test_samples_used_for_construction':False,
              'test_labels_used_for_training_or_selection':False,'native_parameter_values_identical':True,
              'storage_codec':'lossless per-tensor byte shuffle followed by zlib level 3; fused convolution materialized at load'}
    save_json(args.output.parent/'frozen.json',report)
    print(json.dumps(report,indent=2),flush=True)


if __name__ == '__main__':
    main()
