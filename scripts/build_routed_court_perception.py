"""Preserve the native tiny-ball decoder using the same input convolution as YOLO26x pose and actions."""
from pathlib import Path
import json

import torch
from ultralytics import YOLO

from train_court_perception import BUNDLE, OUT as SPATIAL, ROOT, digest
from volleymole.court_perception import MODEL_ID as SHARED
from volleymole.court_perception_routed import MODEL_ID, RoutedCourtPerception


@torch.no_grad()
def main():
    torch.set_num_threads(2)
    directory = SPATIAL.parent/"spatial-routed"
    directory.mkdir(parents=True, exist_ok=True)
    shared = SPATIAL/(SHARED+".pt")
    checkpoint = torch.load(shared, weights_only=True, map_location="cpu")
    source = BUNDLE/"ball.pt"
    detector = YOLO(str(source)).model.eval()
    configs = {"pose":checkpoint["pose_config"],"ball":detector.yaml}
    net = RoutedCourtPerception(configs).eval()
    other = {k:v for k,v in checkpoint["state_dict"].items() if not k.startswith("auxiliary.")}
    missing = net.load_state_dict(other, strict=False)
    assert not missing.unexpected_keys and all(k.startswith("auxiliary.") for k in missing.missing_keys)
    first, *rest = detector.model
    net.auxiliary.normalize.load_state_dict(first.bn.state_dict())
    for head_layer, old_layer in zip(net.auxiliary.tail,rest,strict=True):
        head_layer.load_state_dict(old_layer.state_dict())
    basis = net.pose.model[0].conv.weight.double().flatten(1)
    required = first.conv.weight.double().flatten(1)
    coefficients = torch.linalg.lstsq(basis.T,required.T,driver="gelsd").solution.T
    torch.testing.assert_close(coefficients@basis, required, rtol=1e-8,atol=1e-10)
    net.auxiliary.projection.weight.copy_(coefficients.float()[:,:,None,None])
    state = net.state_dict()
    # Retain every bit of the original FP16 expert and pose weights.
    for k,w in state.items():
        if ((k.startswith("pose.") or k.startswith("auxiliary.")) and w.is_floating_point() and
                k!="auxiliary.projection.weight"):
            state[k]=w.half()
    path = directory/(MODEL_ID+".pt")
    torch.save({"architecture":MODEL_ID,"configs":configs,"state_dict":state},path)
    loaded = RoutedCourtPerception.from_checkpoint(path)
    # The equivalence check is synthetic and independent of all development and test images.
    generator = torch.Generator().manual_seed(821)
    x = torch.rand(2,3,128,192,generator=generator)
    p = loaded.pyramid(x)
    expected = first.conv(x)
    actual = loaded.auxiliary.projection(p.stem)
    torch.testing.assert_close(actual, expected, rtol=5e-5,atol=1e-5)
    approx,_ = loaded.auxiliary(p)[0]
    true,_ = detector(x)[0]
    max_box_err = float((approx[:,:4] - true[:,:4]).abs().max())
    score_delta = float((approx[:,4] - true[:,4]).abs().max())
    torch.testing.assert_close(approx[:,:4], true[:,:4], rtol=1e-4,atol=.005)
    torch.testing.assert_close(approx[:,4],true[:,4],rtol=1e-4,atol=1e-5)
    record={"checkpoint_sha256":digest(path),"bytes":path.stat().st_size,
            "test_labels_used_for_training_or_selection":False,
            "input_sha256":{"shared_spatial":digest(shared),"auxiliary_teacher":digest(source)},
            "parameter_count":sum(v.numel() for v in loaded.parameters()),
            "shared_pose_backbone_excluding_head_parameters":sum(p.numel() for l in loaded.pose.model[:-1] for p in l.parameters()),
            "expert_parameters":sum(p.numel() for p in loaded.auxiliary.parameters()),
            "rank_of_shared_rgb_filters":int(torch.linalg.matrix_rank(basis)),
            "input_patch_dimension":27,"shared_channels":len(basis),
            "normalized_RGB_patch_reconstruction_max_abs_kernel_error":float((coefficients@basis-required).abs().max()),
            "synthetic_output_check":{"images":len(x),"max_abs_box_delta_pixels":max_box_err,
                                      "max_abs_confidence_delta":score_delta},
            "policy":"The deep pose and action heads share the entire FPN. The nine-frame tracking head and sparse auxiliary fallback use the shared first convolution. The auxiliary readout spans the original ball filters exactly before nonlinearities. Native auxiliary and action operating thresholds retained."}
    (directory/"freeze.json").write_text(json.dumps(record,indent=2))


if __name__=="__main__":
    main()
