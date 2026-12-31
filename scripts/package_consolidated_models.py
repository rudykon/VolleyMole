"""Package two multitask visual checkpoints with the verified sound and speech models."""
import argparse
from pathlib import Path
import shutil
import sys
from tempfile import TemporaryDirectory

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from volleymole.common import digest, read_json, save_json
from volleymole.consolidated_models import TASKS, validate_manifest
from volleymole.model_catalog import CATALOG, verify_optional_model


AUDIO = {'crowd_reaction': 'crowd-reaction-panns-cnn14-context',
         'narration_asr': 'narration-asr-whisper-small-decoder-ft'}
COURT = 'court-perception-yolo26x-class-experts'
RALLY = 'rally-state-action-videomae-resnet18-bigru-shared-patch-experts'
ARCHITECTURES = {COURT: 'YOLO26x-Pose 共享特征金字塔、九帧热图与按类别路由的 YOLOv8n 专家',
                 RALLY: '共享 4×4 RGB 卷积基底，VideoMAE Base 状态专家与 ResNet18 + 双向 GRU 动作专家'}


def add_model(stage, model_id, architecture, tasks, primary, sources):
    if Path(model_id).name != model_id or model_id in {'.', '..', ''}:
        raise ValueError(f'Invalid model ID: {model_id}')
    directory = stage / model_id
    directory.mkdir()
    files = {}
    for source in sources:
        destination = directory / source.name
        # Training tools may overwrite a checkpoint in place on the next run.
        # Keep the published bytes independent of those working files.
        shutil.copyfile(source, destination)
        files[str(destination.relative_to(stage))] = {
            'bytes': destination.stat().st_size, 'sha256': digest(destination)}
    return {'model_id': model_id, 'architecture': architecture, 'tasks': tasks,
            'primary': str((directory / primary.name).relative_to(stage)), 'files': files}


def build(args):
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=args.output.parent, prefix='.assembling-four-') as temporary:
        stage = Path(temporary) / 'bundle'
        stage.mkdir()
        models = {}
        for role, path, architecture, tasks in (
                ('court_perception', args.spatial, args.spatial_architecture, list(TASKS['court_perception'])),
                ('rally_sequence', args.temporal, args.temporal_architecture, list(TASKS['rally_sequence']))):
            architecture = architecture or ARCHITECTURES.get(path.stem)
            if not architecture:
                raise ValueError(f'Provide an architecture description for {path.stem}')
            models[role] = add_model(stage, path.stem, architecture, tasks, path, [path])
        for role, name in AUDIO.items():
            info = CATALOG[name]
            primary = args.reference / info['path']
            checked = verify_optional_model(args.reference, name)[name]
            models[role] = add_model(stage, name, info['backbone'], [info['role']], primary,
                                     [Path(f['path']) for f in checked['files']])
            for file in checked['files']:
                relative = f"{name}/{Path(file['path']).name}"
                if models[role]['files'][relative]['sha256'] != file['sha256']:
                    raise ValueError(f'Source changed during packaging: {relative}')
        manifest = {'schema_version': 1, 'purpose': 'candidate_evaluation',
                    'models': models}
        validate_manifest(manifest)
        save_json(stage / 'manifest.json', manifest)
        if args.output.exists():
            if read_json(args.output / 'manifest.json') != manifest:
                raise FileExistsError(f'Different model set already exists in {args.output}')
            expected = {name: details for model in models.values() for name, details in model['files'].items()}
            actual = {str(p.relative_to(args.output)) for p in args.output.rglob('*') if p.is_file()}
            if actual != set(expected) | {'manifest.json'} or any(
                    digest(args.output / name) != details['sha256'] for name, details in expected.items()):
                raise ValueError(f'Existing model set is incomplete or has changed: {args.output}')
        else:
            stage.rename(args.output)
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    training = ROOT/'runs/consolidate-models'
    parser.add_argument('--spatial', type=Path, default=training/'spatial-class-routed'/(COURT+'.pt'))
    parser.add_argument('--spatial-architecture')
    parser.add_argument('--temporal', type=Path, default=training/'temporal-experts'/(RALLY+'.pt'))
    parser.add_argument('--temporal-architecture')
    parser.add_argument('--reference', type=Path, default=ROOT / 'runs/optimize-models/bundle')
    parser.add_argument('--output', type=Path, default=ROOT/'models/match-analysis-four')
    args = parser.parse_args()
    for model in build(args)['models'].values():
        print(model['model_id'], model['primary'])


if __name__ == '__main__':
    main()
