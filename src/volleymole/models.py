"""Explicit model acquisition. No network access occurs during inference.

Only pinned bytes are accepted, including before loading pickle-based weights.
ZIP members are read individually; archive paths are never extracted to disk.
"""
import argparse
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
from urllib.request import urlopen
import zipfile

from .common import APP, ROOT, digest, read_json
from .model_catalog import (CATALOG, CORE_ROLES, OPTIONAL_ROLES, PANNS_EXPORT_PREFIX, model_id_for_hash,
                            optional_inventory, selected_model_directory, verify_optional_model)
from . import consolidated_models


# Transformers loads these three native files together from one directory.
STATE_FILES = {'state_weights': 'model.safetensors', 'state_config': 'config.json',
               'state_processor': 'preprocessor_config.json'}


class ModelRegistry:
    def __init__(self, directory=None, manifest=None):
        self.directory = selected_model_directory(directory, root=ROOT, manifest=manifest)
        # An explicit manifest lets a local training run pin its own weight hashes.
        self.consolidated = None
        local = self.directory / 'manifest.json'
        if manifest is None and local.is_file():
            try:
                record = read_json(local)
            except (UnicodeDecodeError, json.JSONDecodeError):
                if any(self.directory.glob('court-perception-*')):
                    raise ValueError(f'四模型清单无法解析：{local}') from None
                record = None
            if isinstance(record, dict) and record.get('purpose') == 'candidate_evaluation':
                self.consolidated = record
        self.manifest = self.consolidated or read_json(
            manifest or os.environ.get('VOLLEYMOLE_MODEL_MANIFEST') or APP/'model_manifest.json')
        self._members = {}
        self._model_ids = {}
        if self.manifest.get('purpose') == 'candidate_evaluation':
            self.consolidated = self.manifest
            consolidated_models.validate_manifest(self.manifest)
            self.entries = {}
            for slot, entry in self.manifest['models'].items():
                name = entry['model_id']
                self._members[name] = [slot]
                self._model_ids[slot] = name
                self.entries[slot] = {**entry, 'path': entry['primary'], **entry['files'][entry['primary']]}
            return
        self.entries = self.manifest['models']
        for slot, entry in self.entries.items():
            if slot in ('state_config', 'state_processor') and 'state_weights' in self.entries:
                continue
            role = CORE_ROLES.get(slot)
            known_id = model_id_for_hash(role, entry['sha256'])
            declared = entry.get('model_id')
            if known_id:
                model_id = known_id
            elif declared and declared not in CATALOG:
                model_id = declared
            else:
                model_id = f"{role or slot}-custom-{entry['sha256'][:12]}"
            members = [n for n in STATE_FILES if n in self.entries] if slot == 'state_weights' else [slot]
            if model_id in self._members or (model_id in self.entries and model_id != slot):
                raise ValueError(f'模型标识与清单内另一项重复：{model_id}')
            self._members[model_id] = members
            for name in members:
                if self.entries[name].get('model_id', model_id) != model_id:
                    raise ValueError(f'模型标识与 {slot} 的角色或权重 SHA-256 不一致：{name}')
                if slot == 'state_weights' and known_id and name != slot:
                    pin = CATALOG[known_id]['companions'][STATE_FILES[name]]
                    if any(self.entries[name][field] != pin[field] for field in ('bytes', 'sha256')):
                        raise ValueError(f'{known_id} 的 {name} 与已登记模型组件不匹配')
                self._model_ids[name] = model_id

    def _select(self, names):
        """Expand model IDs while retaining support for individual manifest slots."""
        selected = []
        for name in names:
            if name in self.entries:
                selected.append(name)
                continue
            if name not in self._members:
                raise ValueError(f'当前清单没有可管理模型 {name}，请查看 volleymole models list')
            members = self._members[name]
            if 'state_weights' in members and len(members) != len(STATE_FILES):
                raise ValueError(f'{name} 的清单缺少状态分类权重、配置或预处理文件')
            selected.extend(members)
        return list(dict.fromkeys(selected))

    def _file_slot(self, name):
        if name in self.entries:
            return name
        names = self._select([name])
        if len(names) != 1:
            raise ValueError(f'模型 {name} 包含多个文件，请指定单个清单项：{", ".join(names)}')
        return names[0]

    def inventory(self):
        """Describe the selected artifacts without loading the inference frameworks."""
        if self.consolidated:
            return consolidated_models.inventory(self.directory, self.consolidated['models'])
        rows = []
        for model_id, names in self._members.items():
            model = CATALOG.get(model_id)
            metadata = ({field: model[field] for field in ('title', 'backbone', 'method', 'variant')}
                        if model else {'title': names[0], 'backbone': '未登记', 'method': '未登记', 'variant': 'custom'})
            files = []
            for name in names:
                entry = self.entries[name]
                path = self.target(name)
                present = path.is_file()
                files.append({'name': name, 'path': str(path), 'bytes': entry['bytes'],
                              'present': present, 'size_matches': present and path.stat().st_size == entry['bytes']})
            rows.append({'id': model_id, 'role': CORE_ROLES.get(names[0], names[0]),
                         **metadata, 'files': files, 'managed': True, 'verifiable': True,
                         'downloadable': all(self.entries[n].get('download') in self.manifest.get('downloads', {}) for n in names)})
        return rows + optional_inventory(self.directory)

    def target(self, name):
        name = self._file_slot(name)
        canonical = self._path(name)
        if not self.entries[name].get('legacy_path'):
            return canonical
        # Prefer one layout for the entire model, including Hugging Face sidecars.
        # A partial canonical installation must never borrow configuration from another layout.
        members = self._members[self._model_ids[name]]
        if any(self._path(n).exists() or not self.entries[n].get('legacy_path') for n in members):
            return canonical
        if any(self._path(n, 'legacy_path').exists() for n in members):
            return self._path(name, 'legacy_path')
        return canonical

    def _path(self, name, field='path'):
        relative = Path(self.entries[name][field])
        path = (self.directory/relative).resolve()
        if relative.is_absolute() or not path.is_relative_to(self.directory):
            raise ValueError('Model manifest contains an unsafe path')
        return path

    def verify(self, names=None):
        if self.consolidated:
            if not names:
                consolidated_models.verify_weight_inventory(self.directory, self.entries)
            return {slot: consolidated_models.verify_model(self.directory, self.entries[slot])
                    for slot in self._select(names or self.entries)}
        results = {}
        core = []
        for name in names or self.entries:
            if name not in self.entries and (CATALOG.get(name, {}).get('role') in OPTIONAL_ROLES
                                             or name.startswith(PANNS_EXPORT_PREFIX)):
                results.update(verify_optional_model(self.directory, name))
            else:
                core.append(name)
        for name in self._select(core):
            entry = self.entries[name]
            path = self.target(name)
            if not path.is_file():
                raise FileNotFoundError(f'Missing model {name}: {path}; run volleymole models fetch or import-file')
            if path.stat().st_size != entry['bytes'] or digest(path) != entry['sha256']:
                raise ValueError(f'Model hash mismatch: {name}; refusing to load unverified weights')
            results[name] = {'model_id': self._model_ids[name], 'path': str(path),
                             'bytes': entry['bytes'], 'sha256': entry['sha256']}
        if all(slot in results for slot in STATE_FILES):
            directory = Path(results['state_weights']['path']).parent
            if any(Path(results[slot]['path']) != (directory / filename).resolve()
                   for slot, filename in STATE_FILES.items()):
                raise ValueError('状态模型必须验证 Transformers 实际加载的同目录权重、配置和预处理文件')
        return results

    def install(self, name, stream):
        """Validate in a sibling temporary file, then atomically replace only this model."""
        name = self._file_slot(name)
        target = self._path(name)
        target.parent.mkdir(parents=True, exist_ok=True)
        entry = self.entries[name]
        temporary = None
        try:
            with tempfile.NamedTemporaryFile(dir=target.parent, prefix=target.name+'.', suffix='.partial', delete=False) as out:
                temporary = Path(out.name)
                size, hashed = 0, hashlib.sha256()
                for chunk in iter(lambda: stream.read(4*1024*1024), b''):
                    size += len(chunk)
                    if size > entry['bytes']:
                        raise ValueError(f'Oversized model download: {name}')
                    hashed.update(chunk)
                    out.write(chunk)
            if size != entry['bytes'] or hashed.hexdigest() != entry['sha256']:
                raise ValueError(f'Model hash mismatch: {name}; existing model unchanged')
            temporary.replace(target)
            temporary = None
        finally:
            if temporary is not None:
                temporary.unlink(missing_ok=True)
        return str(target)

    def fetch(self, names=None):
        groups = {}
        selected_names = self._select(names or self.entries)
        # Restoring a legacy Transformers directory must populate the full
        # canonical group, including files that were valid at the legacy path.
        restore_state = set(STATE_FILES).issubset(selected_names) and any(
            not self.target(n).is_file() for n in STATE_FILES)
        for name in selected_names:
            try:
                self.verify([name])
                if not (restore_state and name in STATE_FILES and self.target(name) != self._path(name)):
                    print(f'{name}: verified, reused', flush=True)
                    continue
            except FileNotFoundError:
                pass
            except ValueError:
                if self.entries[name].get('legacy_path') and self.target(name) != self._path(name):
                    raise
            download = self.entries[name].get('download')
            if not download:
                raise ValueError(f'{name} 仅有本地权重，请从训练产物恢复后再校验')
            groups.setdefault(download, []).append(name)
        for key, selected in groups.items():
            spec = self.manifest['downloads'][key]
            print(f'Downloading {key} for {", ".join(selected)}', flush=True)
            # Fixed public HTTPS sources only; credentials are neither needed nor logged.
            if not spec['url'].startswith('https://'):
                raise ValueError('Model downloads must use HTTPS')
            with tempfile.TemporaryFile() as temp:
                if shutil.which('curl'):
                    # curl handles this host's HTTPS proxy where urllib's TLS
                    # handshake fails, and enforces a total transfer deadline.
                    result = subprocess.run(['curl','--fail','--silent','--show-error','--location',
                        '--proto','=https','--proto-redir','=https','--connect-timeout','30',
                        '--retry','3','--retry-all-errors','--retry-delay','1','--retry-max-time','120',
                        '--max-time','900','--max-filesize',str(spec['max_bytes']),spec['url']],
                        stdout=temp, stderr=subprocess.PIPE, timeout=910)
                    if result.returncode:
                        raise RuntimeError(f'Model download failed: {key}, curl exit {result.returncode}')
                else:
                    with urlopen(spec['url'], timeout=90) as response:
                        count = 0
                        for chunk in iter(lambda: response.read(4*1024*1024), b''):
                            count += len(chunk)
                            if count > spec['max_bytes']:
                                raise ValueError(f'Download too large: {key}')
                            temp.write(chunk)
                if temp.tell() > spec['max_bytes']:
                    raise ValueError(f'Download too large: {key}')
                temp.seek(0)
                if spec.get('sha256'):
                    hashed = hashlib.file_digest(temp, 'sha256').hexdigest()
                    if hashed != spec['sha256']:
                        raise ValueError(f'Archive hash mismatch: {key}')
                    temp.seek(0)
                if spec['format'] == 'zip':
                    with zipfile.ZipFile(temp) as archive:
                        for name in selected:
                            entry = self.entries[name]
                            member = archive.getinfo(entry['member'])
                            if member.file_size != entry['bytes']:
                                raise ValueError(f'Archive member size mismatch: {name}')
                            with archive.open(member) as stream:
                                self.install(name, stream)
                else:
                    if len(selected) != 1:
                        raise ValueError('Raw download must contain exactly one model')
                    self.install(selected[0], temp)
        return self.verify(names)


def argument_parser(*, include_manifest=True):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--directory', type=Path)
    if include_manifest:
        parser.add_argument('--manifest', type=Path, help='显式指定与模型目录匹配的哈希清单')
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('list', help='列出当前模型的功能、底座、版本、方法和文件')
    for command in ('verify', 'fetch'):
        p = sub.add_parser(command)
        p.add_argument('names', nargs='*')
    p = sub.add_parser('import-file')
    p.add_argument('name')
    p.add_argument('source', type=Path)
    return parser


def main(argv=None):
    parser = argument_parser()
    args = parser.parse_args(argv)
    registry = ModelRegistry(args.directory, args.manifest)
    if args.command == 'list':
        result = registry.inventory()
    elif args.command == 'import-file':
        with args.source.open('rb') as stream:
            registry.install(args.name, stream)
        result = registry.verify([args.name])
    elif args.command == 'fetch':
        result = registry.fetch(args.names or None)
    else:
        result = registry.verify(args.names or None)
    print(json.dumps(result, ensure_ascii=False, indent=2))
