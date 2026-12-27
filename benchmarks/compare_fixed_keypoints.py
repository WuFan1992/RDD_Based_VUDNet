"""Compare final A/B descriptors on exactly the same cached ALIKED keypoints."""
import argparse
import csv
import json
from pathlib import Path

import numpy as np
import torch
from benchmarks.fixed_keypoints import FixedKeypointCache, FixedKeypointMatcher
from benchmarks.compare_descriptors import digest


def compare_reports(root):
    root=Path(root)
    summaries={label:json.loads((root/label/'summary.json').read_text()) for label in ('A','B')}
    rows={label:list(csv.DictReader((root/label/'pairs.csv').open(encoding='utf-8'))) for label in ('A','B')}
    key=lambda r:(r['scene'],r['pair_index'],r['image0'],r['image1'])
    if [key(r) for r in rows['A']] != [key(r) for r in rows['B']]:
        raise ValueError('A/B image pairs or order differ')
    metrics=['num_matches','num_geometrically_correct','matching_precision','num_inliers','inlier_ratio']
    paired=[]
    for a,b in zip(rows['A'],rows['B']):
        row={k:a[k] for k in ['pair_id','scene','pair_index','image0','image1']}
        for name in metrics:
            row['A_'+name]=float(a[name]);row['B_'+name]=float(b[name])
            row['delta_'+name]=float(b[name])-float(a[name])
        for label,r in [('A',a),('B',b)]:
            row[label+'_pose_error_deg']=r['pose_error_deg']
            row[label+'_pose_estimation_success']=r['pose_estimation_success']
        paired.append(row)
    with (root/'paired.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=list(paired[0]));writer.writeheader();writer.writerows(paired)
    overall={label:summaries[label]['overall'] for label in ('A','B')}
    delta={k:overall['B'][k]-overall['A'][k] for k,v in overall['A'].items()
           if isinstance(v,(float,int)) and isinstance(overall['B'][k],(float,int))}
    report=dict(A=overall['A'],B=overall['B'],delta_b_minus_a=delta,
                pair_wins={m:sum(r['delta_'+m]>0 for r in paired) for m in metrics})
    (root/'comparison.json').write_text(json.dumps(report,indent=2,allow_nan=False),encoding='utf-8')
    return report


def parse_args():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--weights-a',type=Path,required=True)
    p.add_argument('--weights-b',type=Path,required=True)
    p.add_argument('--config-a',type=Path)
    p.add_argument('--config-b',type=Path)
    p.add_argument('--data-root',type=Path,required=True)
    p.add_argument('--output-dir',type=Path,required=True)
    p.add_argument('--device',default='cuda' if torch.cuda.is_available() else 'cpu')
    p.add_argument('--top-k',type=int,default=4096,help='Maximum ALIKED keypoints per image (1..4096)')
    p.add_argument('--eval-seed',type=int,default=0)
    p.add_argument('--max-pairs',type=int,help='Optional smoke-test prefix across all test groups')
    args=p.parse_args()
    if args.output_dir.exists():p.error('Choose a new output directory; existing results are never overwritten')
    if not 1<=args.top_k<=4096:p.error('--top-k must be 1..4096 (existing ALIKED wrapper limit)')
    if args.max_pairs is not None and args.max_pairs<1:p.error('--max-pairs must be positive')
    return args


@torch.inference_mode()
def main():
    args=parse_args()
    from src.PosA import build
    from benchmarks.mega_1500 import MegaDepthPoseMNNBenchmark
    torch.manual_seed(args.eval_seed)
    np.random.seed(args.eval_seed%(2**32))
    if args.device.startswith('cuda'):
        torch.backends.cudnn.benchmark=False
        torch.backends.cudnn.deterministic=True
    # Existing project wrapper: frozen third-party ALIKED; none of its descriptors are used.
    from third_party import extract_aliked_kpts
    benchmark=MegaDepthPoseMNNBenchmark(data_root=str(args.data_root))
    args.output_dir.mkdir(parents=True,exist_ok=False)
    cache=FixedKeypointCache(args.output_dir/'keypoints',extract_aliked_kpts,args.top_k)
    manifest={k:str(v) if isinstance(v,Path) else v for k,v in vars(args).items()}
    manifest.update(weights_a_sha256=digest(args.weights_a),weights_b_sha256=digest(args.weights_b),
                    config_a_sha256=digest(args.config_a) if args.config_a else None,
                    config_b_sha256=digest(args.config_b) if args.config_b else None,
                    indices_sha256={name:digest(args.data_root/name) for name in benchmark.scene_names},
                    keypoint_detector='project third_party.extract_aliked_kpts; frozen ALIKED',
                    protocol='shared keypoints, descriptor-only bicubic sampling, DualSoftmax(20,0.01)',
                    preprocessing='reuse RDD_helper BGR tensor and resize=1600 convention; no added channel conversion')
    (args.output_dir/'manifest.json').write_text(json.dumps(manifest,indent=2),encoding='utf-8')
    used,counts={},{}
    for label,weights,config in [('A',args.weights_a,args.config_a),('B',args.weights_b,args.config_b)]:
        model=build(config=str(config) if config else None,weights=str(weights)).to(args.device)
        model.eval()
        helper=FixedKeypointMatcher(model,cache)
        benchmark.benchmark(helper,model_name='fixed_ALIKED_'+label,method='sparse',pose_estimator='opencv',
                            output_dir=args.output_dir/label,eval_seed=args.eval_seed,max_pairs=args.max_pairs,
                            metadata=dict(weights=str(weights),weights_sha256=digest(weights),
                                          keypoints='shared frozen ALIKED cache',top_k=args.top_k))
        used[label]=helper.used_keys;counts[label]=helper.pair_keypoint_counts
        if label=='A':cache.freeze()
        del helper,model
        if args.device.startswith('cuda'):torch.cuda.empty_cache()
    if used['A']!=used['B'] or counts['A']!=counts['B']:
        raise ValueError('A/B keypoint coverage differs')
    with (args.output_dir/'A'/'pairs.csv').open(encoding='utf-8') as f:
        pairs=list(csv.DictReader(f))
    with (args.output_dir/'shared_keypoint_counts.csv').open('w',newline='',encoding='utf-8') as f:
        writer=csv.DictWriter(f,fieldnames=['pair_id','scene','image0','image1','num_keypoints0','num_keypoints1'])
        writer.writeheader()
        for pair,(n0,n1) in zip(pairs,counts['A']):
            writer.writerow({**{k:pair[k] for k in ['pair_id','scene','image0','image1']},
                             'num_keypoints0':n0,'num_keypoints1':n1})
    comparison=compare_reports(args.output_dir)
    comparison['keypoint_audit']=dict(unique_images=len(used['A']),all_keypoints_shared=True,
                                     num_pairs=len(counts['A']))
    (args.output_dir/'comparison.json').write_text(json.dumps(comparison,indent=2,allow_nan=False),encoding='utf-8')
    print('A/B fixed-keypoint reports saved to',args.output_dir)


if __name__=='__main__':main()
