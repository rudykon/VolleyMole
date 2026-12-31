"""Check the entire local workspace, including ignored files, without following links."""
import argparse
import os
from pathlib import Path
import re
import shutil
import tempfile


ROOT = Path(__file__).resolve().parents[1]


def prepare_venv(directory):
    """Make Linux venv launcher files independent of symlinks created by installers."""
    directory = ROOT / directory
    if (directory.resolve() != directory or not directory.is_relative_to(ROOT)
            or not (directory / 'pyvenv.cfg').is_file() or (directory / 'bin').is_symlink()):
        raise ValueError(f'需要项目内的实体虚拟环境目录 {directory}')
    binary = directory / 'bin'
    entries = [p for p in binary.iterdir()
               if p.is_symlink() and re.fullmatch(r'python(?:3(?:\.\d+)?)?', p.name)]
    # Resolve every alias before replacing the first member of a chain.
    copies = [(path, path.resolve(strict=True), path.readlink()) for path in entries]
    with tempfile.TemporaryDirectory(dir=binary) as stage:
        for path, source, _ in copies:
            if not source.is_file() or not os.access(source, os.X_OK):
                raise ValueError(f'找不到 Python 解释器 {source}')
            shutil.copy2(source, Path(stage) / path.name)
        for path, _, target in copies:
            if not path.is_symlink() or path.readlink() != target:
                raise ValueError(f'解释器入口已发生变化 {path}')
            (Path(stage) / path.name).replace(path)
    # Linux venv adds this alias even on distributions using lib for all packages.
    alias = directory / 'lib64'
    lib = directory / 'lib'
    if alias.is_symlink() and lib.is_dir() and not lib.is_symlink() and alias.resolve() == lib:
        alias.unlink()


def workspace_links(root):
    def fail(error):
        raise error

    for parent, dirs, files in os.walk(root, onerror=fail, followlinks=False):
        for name in dirs + files:
            if os.path.islink(os.path.join(parent, name)):
                yield (Path(parent) / name).relative_to(root)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--prepare-venv', type=Path, action='append', default=[],
                        help='将指定 Linux 虚拟环境的 Python 入口转换为普通文件，再检查工作区')
    args = parser.parse_args()
    for venv in args.prepare_venv:
        prepare_venv(venv)
    links = sorted(workspace_links(ROOT))
    for path in links:
        print(path)
    print(f'工作区软链接数量 {len(links)}')
    return int(bool(links))


if __name__ == '__main__':
    raise SystemExit(main())
