"""Run an archived experiment with its original model paths, without editing its source."""
import argparse
from contextlib import contextmanager
import errno
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys


ROOT = Path(__file__).resolve().parents[1]
NAMES = ('actions', 'audio', 'state', 'action.pt', 'ball.pt', 'person.pt', 'vball.onnx')


@contextmanager
def legacy_paths(models):
    """Provide independent copies for archived scripts that hard-code original paths."""
    legacy = models / 'legacy'
    if not legacy.is_dir() or legacy.is_symlink():
        raise ValueError(f'找不到本地原版模型目录 {legacy}')
    created = []

    def stage(source, dest):
        if source.is_symlink():
            raise ValueError(f'原版文件必须为实体路径 {source}')
        if source.is_dir():
            dest.mkdir()
            created.append((dest, dest.lstat(), True))
            for child in source.iterdir():
                stage(child, dest / child.name)
        elif source.is_file():
            with source.open('rb') as src, dest.open('xb') as dst:
                try:
                    shutil.copyfileobj(src, dst, 1024 * 1024)
                    dst.flush()
                finally:
                    created.append((dest, os.fstat(dst.fileno()), False))

    try:
        for name in NAMES:
            source = legacy / name
            if os.path.lexists(source):
                stage(source, models / name)
        yield
    finally:
        # Preserve files the experiment changed or replaced, including new directory entries.
        for path, identity, directory in reversed(created):
            try:
                current = path.lstat()
                if not os.path.samestat(current, identity):
                    continue
                if directory:
                    path.rmdir()
                elif current.st_ctime_ns == identity.st_ctime_ns:
                    path.unlink()
            except OSError as error:
                if error.errno not in (errno.ENOENT, errno.ENOTEMPTY, errno.ENOTDIR):
                    raise


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('command', nargs=argparse.REMAINDER, help='原实验命令及其参数')
    args = parser.parse_args()
    if not args.command:
        parser.error('请提供原实验命令')
    with legacy_paths(ROOT / 'models'):
        with subprocess.Popen(args.command) as child:
            signal.signal(signal.SIGTERM, lambda *_: child.terminate())
            return child.wait()


if __name__ == '__main__':
    sys.exit(main())
