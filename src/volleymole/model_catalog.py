"""Names and identities of the project's original and adapted checkpoints."""
from functools import lru_cache
import os
from pathlib import Path

from .common import APP, ROOT, digest, read_json


CATALOG = read_json(APP / 'model_catalog.json')
CORE_ROLES = {
    'vball': 'ball-tracking', 'ball': 'ball-fallback', 'action': 'player-action-detection',
    'person': 'player-pose', 'state_weights': 'rally-state',
}
_LEGACY_OPTIONAL_PATHS = {
    'action-spotting': 'actions/vnl_resnet18_gru.pt',
    'crowd-reaction': 'audio/panns_cnn14_sed.pt',
    'narration-asr': 'asr/model.safetensors',
}
OPTIONAL_ROLES = tuple(_LEGACY_OPTIONAL_PATHS)
PANNS_BASELINE = 'crowd-reaction-panns-cnn14-decisionlevelmax'
PANNS_EXPORT_PREFIX = PANNS_BASELINE + '-local-export-'


def original_model_directory(root=None):
    """Find the workspace's original checkpoints in either supported layout."""
    installed = (Path(root or ROOT) / 'models').resolve()
    legacy = installed / 'legacy'
    if legacy.is_dir() and not legacy.is_symlink() and not (installed / 'manifest.json').is_file():
        return legacy
    return installed


def selected_model_directory(directory=None, *, root=None, manifest=None):
    installed = (Path(root or ROOT) / 'models').resolve()
    active = installed / 'match-analysis-four'
    explicit = directory or os.environ.get('VOLLEYMOLE_MODELS')
    if explicit:
        # Explicitly passing the workspace models root has always selected the originals.
        selected = Path(explicit).absolute()
        # Older commands may still spell the default as models/current.
        if selected != installed / 'current':
            selected = selected.resolve()
            return original_model_directory(root) if selected == installed else selected
    elif manifest or os.environ.get('VOLLEYMOLE_MODEL_MANIFEST') or not os.path.lexists(active):
        return original_model_directory(root)
    if active.is_symlink() or not (active / 'manifest.json').is_file():
        raise ValueError(f'四模型包需要实体目录及清单：{active}')
    return active


def model_id_for_hash(role, sha256):
    return next((name for name, model in CATALOG.items()
                 if model['role'] == role and model['sha256'] == sha256), None)


def _legacy_optional_path(root, role):
    legacy = root / _LEGACY_OPTIONAL_PATHS[role]
    if role == 'crowd-reaction':
        # Older installers wrote the named export into the audio subdirectory.
        named = legacy.with_name(PANNS_BASELINE + '.pt')
        if named.is_file():
            return named
    return legacy


def optional_model_path(directory, role):
    """Find the installed checkpoint for this optional role, including pre-rename layouts."""
    root = selected_model_directory(directory)
    legacy = _legacy_optional_path(root, role)
    variants = {entry['variant']: root / entry['path'] for entry in CATALOG.values() if entry['role'] == role}
    for path in (variants['retrained'], variants['baseline']):
        if path.parent.is_dir():
            return path
    return legacy if legacy.is_file() else variants['baseline']


@lru_cache(maxsize=32)
def _file_hash(path, device, inode, size, changed_ns):
    # Include the inode and change time to invalidate a long-lived web worker's cache on replacement.
    return digest(path)


def installed_model_id(role, path, sha256):
    """Identify a frozen file, or bind an installed PANNs export to its local record."""
    known = model_id_for_hash(role, sha256)
    if known is not None or role != 'crowd-reaction':
        return known
    manifest = Path(path).with_suffix('.manifest.json')
    if not manifest.is_file():
        return None
    try:
        record = read_json(manifest)
    except (OSError, ValueError):
        return None
    local_id = PANNS_EXPORT_PREFIX + sha256[:12]
    info = CATALOG.get(PANNS_BASELINE)
    # Earlier installer records carry the same source hashes, before model_id was added.
    if (info and isinstance(record, dict) and record.get('model_id', local_id) == local_id
            and record.get('model') == 'PANNs Cnn14_DecisionLevelMax'
            and record.get('export_sha256') == sha256 and record.get('local_training') is False
            and record.get('checkpoint_sha256') == info['upstream_checkpoint_sha256']
            and record.get('architecture_sha256') == info['exporter_architecture_sha256']
            and record.get('labels_json_sha256') == info['companions']['{stem}.labels.json']['sha256']):
        return local_id
    return None


def _optional_files(path, info):
    yield path, info
    for template, pin in info.get('companions', {}).items():
        component = path.parent / template.format(stem=path.stem)
        if component.is_file() or not pin.get('optional'):
            yield component, pin


def verify_optional_model(directory, model_id):
    local = model_id.startswith(PANNS_EXPORT_PREFIX)
    info = CATALOG[PANNS_BASELINE if local else model_id]
    root = Path(directory)
    path = root / info['path']
    legacy = _legacy_optional_path(root, info['role'])
    if not path.parent.exists() and legacy.is_file():
        path = legacy
    files = []
    for component, pin in _optional_files(path, info):
        if not component.is_file():
            raise FileNotFoundError(f'{model_id} 缺少文件 {component}')
        size, actual = component.stat().st_size, digest(component)
        if local and component == path:
            matches = installed_model_id('crowd-reaction', path, actual) == model_id
        elif local and component == path.with_suffix('.thresholds.json'):
            from .audio_events import load_sound_thresholds
            load_sound_thresholds(component, path, path.with_suffix('.labels.json'))
            matches = True
        else:
            matches = size == pin['bytes'] and actual == pin['sha256']
        if not matches:
            raise ValueError(f'{model_id} 文件哈希与登记版本不符：{component}')
        files.append({'path': str(component), 'bytes': size, 'sha256': actual})
    if local:
        record = path.with_suffix('.manifest.json')
        files.append({'path': str(record), 'bytes': record.stat().st_size, 'sha256': digest(record)})
    result = {**files[0], 'model_id': model_id, 'files': files}
    if local:
        result.update(variant='local-export', verification='local_install_record',
                      upstream_checkpoint_sha256=info['upstream_checkpoint_sha256'])
    return {model_id: result}


def optional_inventory(directory):
    """Describe optional checkpoints installed in this directory, including legacy or custom bytes."""
    rows = []
    for role in _LEGACY_OPTIONAL_PATHS:
        path = optional_model_path(directory, role)
        baseline = next(name for name, m in CATALOG.items() if m['role'] == role and m['variant'] == 'baseline')
        name = path.parent.name if path.parent.name in CATALOG else baseline
        if path.is_file():
            stat = path.stat()
            fingerprint = _file_hash(path, stat.st_dev, stat.st_ino, stat.st_size, stat.st_ctime_ns)
            name = installed_model_id(role, path, fingerprint)
        if name and name.startswith(PANNS_EXPORT_PREFIX):
            source = CATALOG[PANNS_BASELINE]
            companions = {'{stem}.labels.json': source['companions']['{stem}.labels.json'],
                          '{stem}.manifest.json': {'bytes': path.with_suffix('.manifest.json').stat().st_size}}
            thresholds = path.with_suffix('.thresholds.json')
            if thresholds.is_file():
                companions['{stem}.thresholds.json'] = {'bytes': thresholds.stat().st_size}
            info = {**source, 'variant': 'local-export', 'bytes': path.stat().st_size, 'companions': companions,
                    'method': '本机安装器记录了作者 checkpoint 来源。以本次 TorchScript 导出的实际哈希识别。'}
        else:
            info = CATALOG[name] if name else {
                'title': CATALOG[baseline]['title'], 'backbone': '自定义权重', 'method': '',
                'variant': 'custom', 'bytes': path.stat().st_size,
            }
        files = []
        for component, pin in _optional_files(path, info):
            present = component.is_file()
            files.append({'name': component.name, 'path': str(component), 'bytes': pin['bytes'],
                          'present': present, 'size_matches': present and component.stat().st_size == pin['bytes']})
        rows.append({'id': name or role, 'role': role, 'title': info['title'], 'backbone': info['backbone'],
                     'method': info['method'], 'variant': info['variant'], 'files': files,
                     'managed': False, 'verifiable': name is not None, 'downloadable': False})
    return rows
