"""Compute shared NetVLAD top-1 retrieval for Fire seq-03/04 queries."""
import argparse
import hashlib
import json
from pathlib import Path
from unittest.mock import patch

import cv2
import numpy as np
import torch
from tqdm import tqdm

from .data import images_for
from .download_netvlad import DEST, SIZE


def key(path):
    return f'{path.parent.name}/{path.name}'


def digest(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda: f.read(1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


@torch.inference_mode()
def compute(model, paths, device, resize):
    output = []
    for path in tqdm(paths, desc='NetVLAD'):
        image = cv2.imread(str(path), cv2.IMREAD_COLOR)
        if image is None:
            raise ValueError(f'Cannot read image: {path}')
        h, w = image.shape[:2]
        if max(h, w) > resize:
            factor = resize / max(h, w)
            image = cv2.resize(image, (round(w * factor), round(h * factor)), interpolation=cv2.INTER_AREA)
        image = cv2.cvtColor(image, cv2.COLOR_BGR2RGB)
        tensor = torch.from_numpy(np.ascontiguousarray(image)).permute(2, 0, 1)[None].float().to(device) / 255
        desc = model({'image': tensor})['global_descriptor'][0].float().cpu().numpy()
        if not np.isfinite(desc).all() or np.linalg.norm(desc) < 1e-10:
            raise ValueError(f'Invalid NetVLAD descriptor: {path}')
        output.append(desc / np.linalg.norm(desc))
    return np.stack(output)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--dataset-root', type=Path, default=Path('datasets/fire'))
    parser.add_argument('--output', type=Path, required=True, help='New .npz retrieval file, shared by all methods.')
    parser.add_argument('--netvlad-cache-root', type=Path, default=DEST.parent.parent,
                        help='Directory containing netvlad/VGG16-NetVLAD-Pitts30K.mat')
    parser.add_argument('--device', default='cuda')
    parser.add_argument('--resize', type=int, default=1024)
    parser.add_argument('--max-queries', type=int, help='Smoke test: first N query images in sequence order.')
    parser.add_argument('--max-reference', type=int, help='Smoke test: first N reference images.')
    args = parser.parse_args()
    if args.output.exists():
        parser.error('Output already exists; choose a different output file.')
    if args.resize < 32 or (args.max_queries is not None and args.max_queries < 1) or (args.max_reference is not None and args.max_reference < 1):
        parser.error('Resize must be >= 32 and limits must be positive.')
    device = torch.device(args.device)
    if device.type == 'cuda' and not torch.cuda.is_available():
        raise RuntimeError('CUDA is unavailable; pass --device cpu if needed.')
    checkpoint = args.netvlad_cache_root / 'netvlad/VGG16-NetVLAD-Pitts30K.mat'
    if not checkpoint.is_file() or checkpoint.stat().st_size != SIZE:
        raise FileNotFoundError(f'Official NetVLAD weights missing or incomplete: {checkpoint}. Run python -m benchmarks.7scene.download_netvlad')
    try:
        from hloc.extractors.netvlad import NetVLAD
    except ImportError as exc:
        raise ImportError('Install Hierarchical-Localization (hloc) and scipy to run NetVLAD.') from exc
    refs = images_for(args.dataset_root, 1)[:args.max_reference]
    queries = (images_for(args.dataset_root, 3) + images_for(args.dataset_root, 4))[:args.max_queries]
    # HLoc looks up this exact torch hub cache location; do not download on inference.
    with patch('torch.hub.get_dir', return_value=str(args.netvlad_cache_root.resolve())):
        model = NetVLAD({}).eval().to(device)
    ref_desc = compute(model, refs, device, args.resize)
    query_desc = compute(model, queries, device, args.resize)
    similarity = query_desc @ ref_desc.T
    best = similarity.argmax(axis=1)
    metadata = {'retrieval': 'HLoc NetVLAD VGG16 Pitts30K, cosine similarity, top-1',
                'netvlad_sha256': digest(checkpoint), 'resize_max': args.resize,
                'reference_sequence': 'seq-01', 'query_sequences': ['seq-03', 'seq-04'],
                'num_reference': len(refs), 'num_queries': len(queries),
                'limited_run': args.max_reference is not None or args.max_queries is not None}
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open('xb') as f:
        np.savez_compressed(f, query=np.asarray([key(x) for x in queries]),
                            reference=np.asarray([key(refs[i]) for i in best]),
                            similarity=similarity[np.arange(len(queries)), best],
                            metadata=np.array(json.dumps(metadata)))
    print(f'Saved {len(queries)} retrievals to {args.output}')


if __name__ == '__main__':
    main()
