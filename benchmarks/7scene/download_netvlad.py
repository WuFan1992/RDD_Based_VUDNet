"""Download the official HLoc NetVLAD Pitts30K checkpoint into this benchmark."""
import argparse
import os
from pathlib import Path
import urllib.request

URL = 'https://cvg-data.inf.ethz.ch/hloc/netvlad/Pitts30K_struct.mat'
DEST = Path(__file__).resolve().parent / 'weights/netvlad/VGG16-NetVLAD-Pitts30K.mat'
SIZE = 554551295


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--output', type=Path, default=DEST)
    args = parser.parse_args()
    target = args.output.resolve()
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.is_file() and target.stat().st_size == SIZE:
        print(f'Already downloaded: {target}')
        return
    if target.exists():
        raise FileExistsError(f'Unexpected file already exists: {target}; choose --output or remove it manually.')
    tmp = target.with_name(target.name + '.download')
    if tmp.exists():
        raise FileExistsError(f'Incomplete download exists: {tmp}; remove it manually before retrying.')
    print(f'Downloading {SIZE / 1e6:.1f} MB from {URL} to {target}', flush=True)
    try:
        with urllib.request.urlopen(URL, timeout=120) as source, tmp.open('xb') as dest:
            while True:
                data = source.read(1024 * 1024)
                if not data:
                    break
                dest.write(data)
        if tmp.stat().st_size != SIZE:
            raise ValueError(f'Incomplete NetVLAD file: {tmp.stat().st_size}/{SIZE} bytes')
        os.replace(tmp, target)
    except Exception:
        if tmp.exists():
            tmp.unlink()
        raise
    print(f'Saved: {target}')


if __name__ == '__main__':
    main()
