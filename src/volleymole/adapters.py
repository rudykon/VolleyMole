"""Package-owned inference processes and explicit, source-hash-validated cache imports."""
from pathlib import Path
import fcntl
import hashlib
import json
import shutil
import sys

from .common import APP, Stages, digest, identity, read_json, run, save_json

INFERENCE_FILES = ('common.py','video.py','inference.py','shared.py','state_model.py',
                   'detectors.py','tracker.py','vball_primitives.py','models.py','telemetry.py','gpu_stages.py',
                   'performance.py','pipeline.py')


CONSOLIDATED_FILES = ('consolidated_inference.py','consolidated_models.py','court_perception.py',
                      'court_perception_routed.py','court_class_experts.py','rally_sequence.py','sequence_calibration.py',
                      'court_conditioned_sequence.py','court_temporal_features.py','rally_experts.py','action_spotting.py',
                      'action_evidence.py','event_frames.py')


def inference_signature(source, registry, device, devices=None, performance=None):
    import importlib.metadata as metadata
    from .detectors import resolve_device
    from .gpu_stages import parse_devices
    # Explicit device fingerprints remain reusable without a live GPU (e.g. a
    # render-only resume). The inference worker validates hardware if it runs.
    devices = parse_devices(devices)
    device = devices[0] if devices else (resolve_device(device) if device=='auto' else ('cuda:0' if device=='cuda' else device))
    packages = ('torch','torchvision','transformers','ultralytics','onnxruntime-gpu',
                'numpy','av','opencv-python-headless')
    consolidated = getattr(registry, 'consolidated', None)
    source_files = INFERENCE_FILES + CONSOLIDATED_FILES if consolidated else INFERENCE_FILES
    return {**({'consolidated_manifest_sha256':digest(registry.directory/'manifest.json')}
               if consolidated else {}), 'source': {k:source[k] for k in ('sha256','bytes')}, 'models':registry.entries,
            'performance':performance or {'pipeline_depth':1,'auxiliary_device':None,'vball_engine':'ort'},
            'device':device, 'devices':devices, 'half':not bool(consolidated),
            'code':{name:digest(APP/name) for name in source_files},
            'environment':{name:metadata.version(name) for name in packages}}


def ingest_shared(video, directory, registry, signature, cache_root, force=False, event_frame_cache=None, event_frame_fps=8):
    """Content-addressed inference cache is independent of top-k, style and API calls."""
    consolidated = bool(getattr(registry, 'consolidated', None))
    fingerprint = hashlib.sha256(json.dumps(signature,sort_keys=True).encode()).hexdigest()
    cached = Path(cache_root).resolve()/fingerprint
    cached.mkdir(parents=True,exist_ok=True)
    groups = {'analytics':['detections.jsonl','summary.json'],
              'tracking':['ball.csv','source_pts.csv','summary.json']}
    with (cached/'.lock').open('a') as lock:
        fcntl.flock(lock,fcntl.LOCK_EX)
        state = Stages(cached)
        if force:
            state.data['stages'].pop('shared_inference',None)
        def compute():
            command = [sys.executable,'-m','volleymole.inference','--kind','shared','--video',video,
                '--output',cached,'--models',registry.directory]
            if signature.get('half', True):
                command.append('--half')
            if event_frame_cache:
                command += ['--event-frame-cache',event_frame_cache,'--event-frame-fps',str(event_frame_fps)]
            command += ['--devices', ','.join(signature['devices'])] if signature.get('devices') else ['--device', signature['device']]
            for name,value in signature.get('performance',{}).items():
                if value is not None:
                    command += ['--'+name.replace('_','-'),str(value)]
            run(command,cached/'inference.log')
            summary = read_json(cached/'summary.json')
            if summary['status'] != 'complete':
                raise ValueError('Partial inference cannot be committed to full-match cache')
            artifacts = [cached/k/name for k,names in groups.items() for name in names]
            artifacts += [cached/name for name in ('summary.json','provenance.json','telemetry.json')]
            if consolidated:
                artifacts.append(cached/'action-evidence.json')
            return str(cached),artifacts
        state.execute('shared_inference',signature,compute)
        if event_frame_cache and state.current_run[-1]['status']=='reused':
            save_json(Path(event_frame_cache)/'status.json',{'status':'unavailable'})
        original = read_json(cached/'provenance.json')
        artifacts = []
        for kind,names in groups.items():
            out = directory/kind
            out.mkdir(exist_ok=True)
            for name in names:
                target = out/name
                shutil.copyfile(cached/kind/name,target)
                artifacts.append(target)
            save_json(out/'provenance.json', {'mode':'shared_inference_cache',
                'cache_fingerprint':fingerprint,'cache_path':str(cached),'original':original,
                'module':kind,'shared_decode':True,'cache_status':state.current_run[-1]['status']})
            artifacts.append(out/'provenance.json')
        if consolidated:
            action_path = directory/'action-evidence.json'
            shutil.copyfile(cached/'action-evidence.json', action_path)
            artifacts.append(action_path)
        report = {'cache_path':str(cached),'fingerprint':fingerprint,
                  'cache_status':state.current_run[-1]['status'],
                  'summary':read_json(cached/'summary.json'),
                  'historical_inference_telemetry':read_json(cached/'telemetry.json'),
                  'note':'Historical inference time is not current wall time when the cache is reused.'}
        save_json(directory/'inference_cache.json',report)
        artifacts.append(directory/'inference_cache.json')
    return {k:str(directory/k/names[0]) for k,names in groups.items()},artifacts


def validate_cache(video, cache, kind):
    cache = Path(cache)
    provenance = read_json(cache/'provenance.json')
    manifest_path = cache.parent/'match_manifest.json'
    if manifest_path.is_file():
        expected = read_json(manifest_path)['source']['identity']
    elif provenance.get('mode') == f'consolidated_{kind}_models':
        expected = provenance['source']
    else:
        raise ValueError('Evidence cache requires source identity in its match manifest')
    observed = identity(video)
    if (expected['sha256'], expected['bytes']) != (observed['sha256'], observed['bytes']):
        raise ValueError('Evidence cache belongs to different source bytes')
    if provenance.get('mode') in ('consolidated_shared_models', f'consolidated_{kind}_models'):
        names = ['summary.json', 'detections.jsonl'] if kind == 'analytics' else ['summary.json','ball.csv','source_pts.csv']
        for name in names:
            expected_hash = provenance.get('artifact_sha256', {}).get(name)
            if expected_hash and digest(cache/name) != expected_hash:
                raise ValueError(f'Modified cache artifact: {name}')
    origin = provenance
    while isinstance(origin,dict):
        if origin.get('parameters',{}).get('max_frames') is not None:
            raise ValueError('Partial smoke inference is not a full-match cache')
        origin = origin.get('original')
    for name in ('summary.json',):
        if (cache/name).is_file() and read_json(cache/name).get('status')=='partial_smoke':
            raise ValueError('Partial smoke inference is not a full-match cache')
    # A completed pipeline already recorded the raw artifact hashes. Validate
    # them if present; do not import a silently modified historical detection file.
    state_path = cache.parent/'state.json'
    if state_path.is_file():
        stages = read_json(state_path)['stages']
        evidence_stages = [stages[name] for name in (kind,'inference') if name in stages]
        for file in cache.glob('*'):
            # Match the module-relative suffix too, so relocating a complete
            # verified run does not discard its stored raw-evidence hashes.
            expected = {h for state in evidence_stages for p,h in state.get('artifacts',{}).items()
                        if Path(p).parts[-2:]==(kind,file.name)}
            if expected and (len(expected)!=1 or digest(file) not in expected):
                raise ValueError(f'Modified cache artifact: {file.name}')
    return provenance


def cached_action_evidence(directory, source):
    from .action_evidence import validate_action_evidence
    path = directory/'action-evidence.json'
    if not path.is_file():
        return None
    validate_action_evidence(read_json(path), source)
    hashes = set()
    for origin in (directory/'provenance.json', directory/'analytics/provenance.json', directory/'tracking/provenance.json'):
        if not origin.is_file():
            continue
        record = read_json(origin)
        if record.get('action_evidence_sha256'):
            hashes.add(record['action_evidence_sha256'])
    if (directory/'state.json').is_file():
        stages = read_json(directory/'state.json').get('stages', {})
        for name in ('analytics', 'inference', 'shared_inference'):
            hashes.update(h for p,h in stages.get(name, {}).get('artifacts', {}).items()
                          if Path(p).name == path.name)
    if hashes and hashes != {digest(path)}:
        raise ValueError('Modified cache artifact: action-evidence.json')
    return path


def ingest(kind, video, directory, cache, python, device):
    out = directory/kind
    out.mkdir(exist_ok=True)
    files = {'analytics':['detections.jsonl','summary.json'],
             'tracking':['ball.csv','source_pts.csv']}[kind]
    if cache is not None:
        original = validate_cache(video, cache, kind)
        inputs = [identity(Path(cache)/name) for name in files]
        for name in files:
            shutil.copyfile(Path(cache)/name, out/name)
        save_json(out/'provenance.json', {'mode':'explicit_verified_cache', 'source':identity(video),
            'raw_files':inputs, 'original':original,
            'note':'Imported inference was not recomputed with the current package models.'})
    else:
        from .models import ModelRegistry
        registry = ModelRegistry()
        command = [python, '-m', 'volleymole.inference', '--kind',kind, '--video',video,
                   '--output',out, '--device',device, '--models',registry.directory]
        if not registry.consolidated:
            command.append('--half')
        run(command, out/'inference.log')
    artifacts = [out/name for name in files] + [out/'provenance.json']
    if cache is None and registry.consolidated and kind == 'analytics':
        generated_actions = directory/'action-evidence.json'
        shutil.copyfile(out/'action-evidence.json', generated_actions)
        artifacts.extend([out/'action-evidence.json', generated_actions])
    if cache is None and (out/'telemetry.json').is_file():
        artifacts.append(out/'telemetry.json')
    return str(out/files[0]), artifacts


def ingest_analytics(video, directory, cache, python, device):
    return ingest('analytics', video, directory, cache, python, device)


def ingest_tracking(video, directory, cache, python, device):
    return ingest('tracking', video, directory, cache, python, device)
