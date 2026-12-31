"""Manifest and file checks shared by the local four-model tools and the registry."""
from pathlib import Path
import re

from .common import digest
from .model_catalog import CATALOG


TASKS = {
    'court_perception': ('ball-tracking', 'ball-fallback', 'player-action-detection', 'player-pose'),
    'rally_sequence': ('rally-state', 'action-spotting'),
    'crowd_reaction': ('crowd-reaction',),
    'narration_asr': ('narration-asr',),
}
TITLES = {'court_perception': '球场感知', 'rally_sequence': '回合与时序动作',
          'crowd_reaction': '现场反应', 'narration_asr': '解说转写'}
TASK_NAMES = {'ball-tracking': '主追球', 'ball-fallback': '漏球补检',
              'player-action-detection': '逐帧动作框', 'player-pose': '球员姿态',
              'rally-state': '回合状态', 'action-spotting': '六类动作时间定位',
              'crowd-reaction': '现场笑声、掌声与欢呼', 'narration-asr': '中文解说转写'}
RETAINED = {'crowd_reaction': 'crowd-reaction-panns-cnn14-context',
            'narration_asr': 'narration-asr-whisper-small-decoder-ft'}


def validate_manifest(manifest):
    models = manifest.get('models', {})
    if (manifest.get('schema_version') != 1 or manifest.get('purpose') != 'candidate_evaluation'
            or not isinstance(models, dict) or set(models) != set(TASKS)):
        raise ValueError('四模型清单缺少必需的模型或架构版本')
    ids = set()
    for slot, model in models.items():
        name = model.get('model_id')
        tasks = model.get('tasks')
        if (not isinstance(name, str) or not re.fullmatch(r'[a-z0-9]+(?:-[a-z0-9]+)*', name)
                or name in ids or not isinstance(tasks, list) or len(tasks) != len(TASKS[slot])
                or not all(isinstance(t, str) for t in tasks) or set(tasks) != set(TASKS[slot])
                or not isinstance(model.get('architecture'), str) or not model['architecture'].strip()):
            raise ValueError(f'四模型清单中的身份、任务或架构无效：{slot}')
        ids.add(name)
        files = model.get('files', {})
        primary = model.get('primary')
        if not isinstance(files, dict) or primary not in files:
            raise ValueError(f'四模型清单缺少主权重：{name}')
        for relative, signature in files.items():
            path = Path(relative)
            if (path.parts != (name, path.name) or str(path) != relative
                    or not isinstance(signature, dict) or type(signature.get('bytes')) is not int
                    or signature['bytes'] <= 0 or not re.fullmatch(r'[a-f0-9]{64}', str(signature.get('sha256')))):
                raise ValueError(f'模型文件路径或指纹无效：{relative}')
        if slot in RETAINED:
            info = CATALOG[RETAINED[slot]]
            path = Path(info['path'])
            expected = {str(path): {key: info[key] for key in ('bytes','sha256')}}
            expected.update({str(path.parent / key.format(stem=path.stem)):
                             {field: pin[field] for field in ('bytes','sha256')}
                             for key, pin in info['companions'].items()})
            if name != RETAINED[slot] or primary != str(path) or files != expected:
                raise ValueError(f'保留的音频模型与八模型基线不匹配：{name}')
        elif set(files) != {primary}:
            raise ValueError(f'视觉模型应包含自有底座与任务头的单个检查点：{name}')


def model_file(directory, relative):
    directory = Path(directory).resolve()
    path = (directory / relative).resolve()
    if not path.is_relative_to(directory):
        raise ValueError(f'模型路径越出所选目录：{relative}')
    return path


def verify_model(directory, model):
    checked = []
    for relative, expected in model['files'].items():
        path = model_file(directory, relative)
        if not path.is_file():
            raise FileNotFoundError(path)
        if path.stat().st_size != expected['bytes'] or digest(path) != expected['sha256']:
            raise ValueError(f'模型文件与清单不一致：{path}')
        checked.append({'path': str(path), **expected})
    return {'model_id': model['model_id'], 'path': str(model_file(directory, model['primary'])),
            **model['files'][model['primary']], 'files': checked}


def verify_weight_inventory(directory, models):
    learned = {'.pt', '.pth', '.onnx', '.safetensors', '.bin', '.ckpt', '.engine', '.tflite', '.gguf'}
    declared = {name for model in models.values() for name in model['files']}
    extras = [str(path.relative_to(directory)) for path in directory.rglob('*')
              if path.is_file() and path.suffix.lower() in learned and str(path.relative_to(directory)) not in declared]
    if extras:
        raise ValueError(f'四模型目录还含有未登记的权重：{", ".join(sorted(extras))}')


def inventory(directory, models):
    rows = []
    for role, model in models.items():
        files = []
        for relative, signature in model['files'].items():
            path = model_file(directory, relative)
            present = path.is_file()
            files.append({'name': path.name, 'path': str(path), 'bytes': signature['bytes'],
                          'present': present, 'size_matches': present and path.stat().st_size == signature['bytes']})
        rows.append({'id': model['model_id'], 'role': role, 'title': TITLES[role],
                     'backbone': model['architecture'], 'method': '、'.join(TASK_NAMES[t] for t in model['tasks']),
                     'tasks': model['tasks'],
                     'variant': 'retrained' if role in RETAINED else 'consolidated',
                     'managed': True, 'downloadable': False, 'verifiable': True, 'files': files})
    return rows
