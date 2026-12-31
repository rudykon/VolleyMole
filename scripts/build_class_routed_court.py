"""Build the conservative class routing option without fitting to evaluation labels."""
import argparse
from pathlib import Path

import torch
from ultralytics import YOLO

from volleymole.common import digest, save_json
from volleymole.court_class_experts import CONTACT_CLASSES, ClassRoutedCourt, MODEL_ID


ROOT = Path(__file__).resolve().parents[1]
RUN = ROOT / 'runs/consolidate-models'


@torch.no_grad()
def build(parent, reference, output):
    raw = torch.load(parent, weights_only=True, map_location='cpu')
    detector = YOLO(str(reference)).model.eval()
    configs = {**raw['configs'], 'contact': detector.yaml}
    model = ClassRoutedCourt(configs)
    weights = {('action.shared.' + k[7:] if k.startswith('action.') else k): v
               for k,v in raw['state_dict'].items()}
    missing, extra = model.load_state_dict(weights, strict=False)
    if extra or any(k != 'action.is_contact' and not k.startswith('action.contact.') for k in missing):
        raise ValueError('Unexpected architecture or parent state')
    first, *tail = detector.model
    bank = model.pose.model[0].conv.weight.double().flatten(1)
    native = first.conv.weight.double().flatten(1)
    coefficients = torch.linalg.lstsq(bank.T, native.T, driver='gelsd').solution.T
    if not torch.equal((coefficients.float().double() @ bank).half(), native.half()):
        raise ValueError('Unable to reconstruct native first-layer coefficients')
    contact = model.action.contact
    contact.projection.weight.copy_(coefficients.float()[:,:,None,None])
    contact.normalize.load_state_dict(first.bn.state_dict())
    for layer, old in zip(contact.tail, tail, strict=True):
        layer.load_state_dict(old.state_dict())
    weights.update({'action.is_contact':model.action.is_contact})
    for k,v in contact.state_dict().items():
        weights['action.contact.'+k] = v.half() if k != 'projection.weight' and v.is_floating_point() else v
    model.load_state_dict(weights,strict=True)
    output.mkdir(parents=True,exist_ok=True)
    target = output/(MODEL_ID+'.pt')
    torch.save({'architecture':MODEL_ID,'configs':configs,'state_dict':weights},target)
    loaded = ClassRoutedCourt.from_checkpoint(target)
    pixels = torch.rand(2,3,128,192,generator=torch.Generator().manual_seed(520))
    native_out = detector.fuse(verbose=False)(pixels)[0]
    actual = loaded.action.contact(loaded.pyramid(pixels))[0]
    torch.testing.assert_close(actual,native_out,atol=0,rtol=0)
    save_json(output/'freeze.json',{
        'model_id':MODEL_ID,'checkpoint_sha256':digest(target),'bytes':target.stat().st_size,
        'parent_sha256':digest(parent),'contact_reference_sha256':digest(reference),
        'class_routing':{'shared_deep_pyramid':['serve','receive','set','player-pose'],
                         'contact_expert':list(CONTACT_CLASSES)},
        'selection':'Engineering response to precision/recall tradeoffs observed in the earlier student. '
                    'No sample labels used to compute weights or change the source operating thresholds.',
        'synthetic_full_expert_output_equal':True,'new_parameters':sum(p.numel() for p in contact.parameters())})
    return target


if __name__=='__main__':
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--parent',type=Path,default=RUN/'spatial-routed/court-perception-yolo26x-routed.pt')
    parser.add_argument('--reference',type=Path,default=ROOT/'runs/optimize-models/bundle/action.pt')
    parser.add_argument('--output',type=Path,default=RUN/'spatial-class-routed')
    args=parser.parse_args()
    torch.set_num_threads(2)
    print(build(args.parent,args.reference,args.output))
