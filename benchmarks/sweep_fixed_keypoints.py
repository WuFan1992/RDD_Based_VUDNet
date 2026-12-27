"""Scan Dual-Softmax thresholds on shared ALIKED keypoints, with cached descriptors/matches."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from benchmarks.compare_descriptors import digest
from benchmarks.compare_fixed_keypoints import compare_reports
from benchmarks.fixed_keypoints import FixedKeypointCache
from benchmarks.threshold_replay import DescriptorCache, ThresholdReplay


def scan_tables(root,thresholds):
    root=Path(root)
    curve=[]
    for threshold in thresholds:
        folder=root/f'threshold_{threshold:.12g}'
        compare_reports(folder)
        for label in ['A','B']:
            summary=json.loads((folder/label/'summary.json').read_text())
            for group,stats in [('overall',summary['overall'])]+list(summary['groups'].items()):
                curve.append(dict(model=label,threshold=threshold,group=group,
                                  **{k:v for k,v in stats.items() if not isinstance(v,dict)}))
    write_csv(root/'curves.csv',curve)
    closest=[]
    for group in sorted({r['group'] for r in curve}):
        a=[r for r in curve if r['model']=='A' and r['group']==group]
        b=[r for r in curve if r['model']=='B' and r['group']==group]
        for target in b:
            candidate=min(a,key=lambda r:abs(r['mean_matches']-target['mean_matches']))
            row=dict(group=group,A_threshold=candidate['threshold'],B_threshold=target['threshold'],
                     A_mean_matches=candidate['mean_matches'],B_mean_matches=target['mean_matches'],
                     relative_count_difference=(candidate['mean_matches']-target['mean_matches'])/max(target['mean_matches'],1),
                     note='nearest sampled count only; not exact count matching or an optimal threshold')
            for k in ['matching_precision_pair_mean','mean_inliers','inlier_ratio_pair_mean','auc_5','auc_10','auc_20']:
                row['A_'+k]=candidate[k];row['B_'+k]=target[k]
                row['delta_'+k]=target[k]-candidate[k]
            closest.append(row)
    write_csv(root/'nearest_count.csv',closest)
    return curve


def write_csv(path,rows):
    with path.open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0]));writer.writeheader();writer.writerows(rows)


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    for name in ['weights-a','weights-b','data-root','output-dir']:
        p.add_argument('--'+name,type=Path,required=True)
    for name in ['config-a','config-b','keypoints-from']:
        p.add_argument('--'+name,type=Path)
    p.add_argument('--thresholds',type=float,nargs='+',default=[.001,.003,.01,.03,.1])
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--top-k',type=int,default=4096)
    p.add_argument('--eval-seed',type=int,default=0)
    p.add_argument('--max-pairs',type=int)
    args=p.parse_args()
    if args.output_dir.exists():p.error('Choose a new output directory; existing results are never overwritten')
    if not 1<=args.top_k<=4096:p.error('--top-k must be 1..4096')
    if args.max_pairs is not None and args.max_pairs<1:p.error('--max-pairs must be positive')
    if any(not np.isfinite(t) or not 0<=t<=1 for t in args.thresholds):p.error('thresholds must be finite in [0,1]')
    args.thresholds=sorted(set(args.thresholds))
    if len({f'{t:.12g}' for t in args.thresholds})!=len(args.thresholds):p.error('Thresholds are too close for distinct output names')
    if args.keypoints_from:
        if (args.keypoints_from/'keypoints').is_dir():args.keypoints_from=args.keypoints_from/'keypoints'
        if not (args.keypoints_from/'index.json').is_file():p.error('--keypoints-from must contain index.json or a keypoints/ subdirectory')
        manifest=args.keypoints_from.parent/'manifest.json'
        if manifest.is_file() and json.loads(manifest.read_text()).get('top_k')!=args.top_k:
            p.error('Cached --top-k differs from requested --top-k')
    return args


@torch.inference_mode()
def main():
    args=parse_args()
    from src.PosA import build
    from benchmarks.mega_1500 import MegaDepthPoseMNNBenchmark
    torch.manual_seed(args.eval_seed);np.random.seed(args.eval_seed%(2**32))
    if args.device.startswith('cuda'):
        torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True
    benchmark=MegaDepthPoseMNNBenchmark(data_root=str(args.data_root))
    args.output_dir.mkdir(parents=True,exist_ok=False)
    if args.keypoints_from:
        cache=FixedKeypointCache.open_frozen(args.keypoints_from,args.top_k)
    else:
        from third_party import extract_aliked_kpts
        cache=FixedKeypointCache(args.output_dir/'keypoints',extract_aliked_kpts,args.top_k)
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    manifest.update(weights_a_sha256=digest(args.weights_a),weights_b_sha256=digest(args.weights_b),
                    config_a_sha256=digest(args.config_a) if args.config_a else None,
                    config_b_sha256=digest(args.config_b) if args.config_b else None,
                    indices_sha256={name:digest(args.data_root/name) for name in benchmark.scene_names},
                    keypoint_cache=str(cache.directory.resolve()),
                    source_keypoint_index_sha256=digest(cache.directory/'index.json') if args.keypoints_from else None,
                    protocol='fixed ALIKED; descriptor cache per image; threshold-independent mutual DualSoftmax maxima per pair; confidence>=threshold')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    for threshold in args.thresholds:(args.output_dir/f'threshold_{threshold:.12g}').mkdir()
    audit={}
    for label,weights,config in [('A',args.weights_a,args.config_a),('B',args.weights_b,args.config_b)]:
        model=build(config=str(config) if config else None,weights=str(weights)).to(args.device)
        model.eval()
        base=DescriptorCache(model,cache,args.output_dir/'descriptors'/label)
        helper=ThresholdReplay(base,args.output_dir/'matches'/label)
        reference=None
        for threshold in args.thresholds:
            helper.pair_keypoint_counts=[];helper.used_keys=set()
            print(f'Evaluating {label} threshold={threshold}',flush=True)
            benchmark.benchmark(helper,model_name=f'fixed_ALIKED_{label}',method='sparse',pose_estimator='opencv',
                output_dir=args.output_dir/f'threshold_{threshold:.12g}'/label,
                eval_seed=args.eval_seed,max_pairs=args.max_pairs,matching_threshold=threshold,
                metadata=dict(weights=str(weights),weights_sha256=digest(weights),
                              keypoints='shared frozen ALIKED',top_k=args.top_k))
            coverage=(helper.used_keys.copy(),helper.pair_keypoint_counts.copy())
            if reference is None:reference=coverage
            elif reference!=coverage:raise ValueError('Keypoint coverage changed across thresholds')
        audit[label]=reference
        if not cache.frozen:cache.freeze()
        del helper,base,model
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    if audit['A']!=audit['B']:raise ValueError('A/B keypoint coverage differs')
    (args.output_dir/'keypoint_audit.json').write_text(json.dumps(dict(all_keypoints_shared=True,
        unique_images=len(audit['A'][0]),num_pairs=len(audit['A'][1])),indent=2),encoding='utf-8')
    scan_tables(args.output_dir,args.thresholds)
    print('Threshold scan saved to',args.output_dir)


if __name__=='__main__':main()
