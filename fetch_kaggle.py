"""Download outputs of all public notebooks and datasets of the competition (needs Kaggle CLI + token).

Usage: python fetch_kaggle.py [DIR]   then   python harvest.py DIR
Already downloaded notebooks are skipped, so it can be re-run daily.
"""
import csv
import io
import subprocess
import sys
from pathlib import Path

COMP = 'squares-in-squares'
OUT = Path(sys.argv[1] if len(sys.argv) > 1 else 'kaggle_public')


def _rows(args: list[str]) -> list[dict]:
    r = subprocess.run(['kaggle', *args, '--csv'], capture_output=True, text=True)
    return list(csv.DictReader(io.StringIO(r.stdout))) if r.returncode == 0 else []


def kernels() -> list[str]:
    refs, page = [], 1
    while rows := _rows(['kernels', 'list', '--competition', COMP, '--page-size', '100', '-p', str(page)]):
        refs += [r['ref'] for r in rows]
        page += 1
    return refs


def main() -> None:
    OUT.mkdir(exist_ok=True)
    refs = kernels()
    print(f'{len(refs)} public notebooks')
    for ref in refs:
        dst = OUT / 'kernels' / ref.replace('/', '__')
        if dst.exists():
            continue
        dst.mkdir(parents=True)
        subprocess.run(['kaggle', 'kernels', 'output', ref, '-p', str(dst)], capture_output=True)
    for r in _rows(['datasets', 'list', '-s', 'squares in squares']):
        dst = OUT / 'datasets' / r['ref'].replace('/', '__')
        if not dst.exists():
            dst.mkdir(parents=True)
            subprocess.run(['kaggle', 'datasets', 'download', r['ref'], '-p', str(dst), '--unzip'], capture_output=True)


if __name__ == '__main__':
    main()
