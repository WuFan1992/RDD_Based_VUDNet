import sys
sys.path.append(".")
import numpy as np
import torch
from PIL import Image
import tqdm
import cv2
import argparse
import matplotlib.pyplot as plt
import matplotlib
import os
import hashlib
from pathlib import Path
from benchmarks.pose_diagnostics import pair_record, export_report
from benchmarks.utils import pose_auc, angle_error_vec, angle_error_mat, symmetric_epipolar_distance, compute_symmetrical_epipolar_errors, compute_pose_error, compute_relative_pose, estimate_pose, dynamic_alpha


"""
python -m benchmarks.mega_1500   --data_root datasets/megadepth_test_1500   --weights checkpoints/rdd-epoch=19-auc@10=0.548.ckpt  --config descriptor_c_positive_cap_negative_redistribution.yaml   --method sparse   --pose_estimator opencv   --eval-seed 0   --epi-threshold 1e-4   --coverage-grid-size 8   --output-dir results/cap_circle_pose/seed0/CR_2.0 
"""


def make_matching_figure(
        img0, img1, mkpts0, mkpts1, color,
        kpts0=None, kpts1=None, text=[], dpi=75, path=None):
    # draw image pair
    assert mkpts0.shape[0] == mkpts1.shape[0], f'mkpts0: {mkpts0.shape[0]} v.s. mkpts1: {mkpts1.shape[0]}'
    fig, axes = plt.subplots(1, 2, figsize=(10, 6), dpi=dpi)
    axes[0].imshow(img0, cmap='gray')
    axes[1].imshow(img1, cmap='gray')
    for i in range(2):   # clear all frames
        axes[i].get_yaxis().set_ticks([])
        axes[i].get_xaxis().set_ticks([])
        for spine in axes[i].spines.values():
            spine.set_visible(False)
    plt.tight_layout(pad=1)
    
    if kpts0 is not None:
        assert kpts1 is not None
        axes[0].scatter(kpts0[:, 0], kpts0[:, 1], c='w', s=2)
        axes[1].scatter(kpts1[:, 0], kpts1[:, 1], c='w', s=2)

    # draw matches
    if mkpts0.shape[0] != 0 and mkpts1.shape[0] != 0:
        fig.canvas.draw()
        transFigure = fig.transFigure.inverted()
        fkpts0 = transFigure.transform(axes[0].transData.transform(mkpts0))
        fkpts1 = transFigure.transform(axes[1].transData.transform(mkpts1))
        fig.lines = [matplotlib.lines.Line2D((fkpts0[i, 0], fkpts1[i, 0]),
                                            (fkpts0[i, 1], fkpts1[i, 1]),
                                            transform=fig.transFigure, c=color[i], linewidth=1)
                                        for i in range(len(mkpts0))]
        
        axes[0].scatter(mkpts0[:, 0], mkpts0[:, 1], c=color, s=4)
        axes[1].scatter(mkpts1[:, 0], mkpts1[:, 1], c=color, s=4)

    # put txts
    txt_color = 'k' if img0[:100, :200].mean() > 200 else 'w'
    fig.text(
        0.01, 0.99, '\n'.join(text), transform=fig.axes[0].transAxes,
        fontsize=15, va='top', ha='left', color=txt_color)

    # save or return figure
    if path:
        plt.savefig(str(path), bbox_inches='tight', pad_inches=0)
        plt.close()
    else:
        return fig

def error_colormap(err, thr, alpha=1.0):
    assert alpha <= 1.0 and alpha > 0, f"Invaid alpha value: {alpha}"
    x = 1 - np.clip(err / (thr * 2), 0, 1)
    return np.clip(
        np.stack([2-x*2, x*2, np.zeros_like(x), np.ones_like(x)*alpha], -1), 0, 1)

def _make_evaluation_figure(img0, img1, kpts0, kpts1, epi_errs, e_t, e_R, alpha='dynamic', path=None, epi_threshold=1e-4):
    conf_thr = epi_threshold
    
    img0 = np.array(img0)
    img1 = np.array(img1)
    
    kpts0 = kpts0
    kpts1 = kpts1
    
    epi_errs = epi_errs.cpu().numpy()
    correct_mask = epi_errs < conf_thr
    precision = np.mean(correct_mask) if len(correct_mask) > 0 else 0
    n_correct = np.sum(correct_mask)
    
    # recall might be larger than 1, since the calculation of conf_matrix_gt
    # uses groundtruth depths and camera poses, but epipolar distance is used here.

    # matching info
    if alpha == 'dynamic':
        alpha = dynamic_alpha(len(correct_mask))
    color = error_colormap(epi_errs, conf_thr, alpha=alpha)
    
    text = [
        f'#Matches {len(kpts0)}',
        f'Precision({conf_thr:.2e}) ({100 * precision:.1f}%): {n_correct}/{len(kpts0)}',
        f'e_t: {e_t:.2f} | e_R: {e_R:.2f}',
    ]
    
    # make the figure
    figure = make_matching_figure(img0, img1, kpts0, kpts1,
                                  color, text=text, path=path)
    return figure

class MegaDepthPoseMNNBenchmark:
    def __init__(self, data_root="./megadepth_test_1500", scene_names = None) -> None:
        if scene_names is None:
            self.scene_names = [
                #"0015_0.1_0.3.npz",
                #"0015_0.3_0.5.npz",
                "0022_0.1_0.3.npz",
                "0022_0.3_0.5.npz",
                "0022_0.5_0.7.npz",
            ]

        else:
            self.scene_names = scene_names
        self.scenes = [
            np.load(f"{data_root}/{scene}", allow_pickle=True)
            for scene in self.scene_names
        ]
        self.data_root = data_root

    def benchmark(self, model_helper, model_name = None, scale_intrinsics = False, calibrated = True, plot_every_iter=1, plot=False, method='sparse', pose_estimator='opencv', output_dir=None, epi_threshold=1e-4, eval_seed=None, metadata=None, max_pairs=None, matching_threshold=0.01, coverage_grid_size=8):
        
        if not np.isfinite(matching_threshold) or not 0 <= matching_threshold <= 1:
            raise ValueError('matching_threshold must be within [0,1]')
        if max_pairs is not None and max_pairs < 1:
            raise ValueError('max_pairs must be positive')
        if not calibrated:
            raise ValueError('Only calibrated pose estimation is supported')
        if epi_threshold <= 0 or not np.isfinite(epi_threshold):
            raise ValueError('epi_threshold must be finite and positive')
        if coverage_grid_size < 1:
            raise ValueError('coverage_grid_size must be positive')
        if output_dir is not None:
            Path(output_dir).mkdir(parents=True, exist_ok=False)
        records = []
        with torch.no_grad():
            data_root = self.data_root
            tot_e_t, tot_e_R, tot_e_pose = [], [], []
            thresholds = [5, 10, 20]
            for scene_ind in range(len(self.scenes)):
                import os
                scene_name = os.path.splitext(self.scene_names[scene_ind])[0]
                print(f"Processing {scene_name}")
                scene = self.scenes[scene_ind]
                pairs = scene["pair_infos"]
                intrinsics = scene["intrinsics"]
                poses = scene["poses"]
                im_paths = scene["image_paths"]
                pair_inds = range(len(pairs))
                for pairind in tqdm.tqdm(pair_inds):
                    if max_pairs is not None and len(records) >= max_pairs:
                        break
                    idx0, idx1 = pairs[pairind][0]
                    K0 = intrinsics[idx0].copy()
                    T0 = poses[idx0].copy()
                    R0, t0 = T0[:3, :3], T0[:3, 3]
                    K1 = intrinsics[idx1].copy()
                    T1 = poses[idx1].copy()
                    R1, t1 = T1[:3, :3], T1[:3, 3]
                    R, t = compute_relative_pose(R0, t0, R1, t1)
                    T0_to_1 = np.concatenate((R,t[:,None]), axis=-1)
                    im_A_path = f"{data_root}/{im_paths[idx0]}"
                    im_B_path = f"{data_root}/{im_paths[idx1]}"
                    
                    im_A = cv2.imread(im_A_path)
                    im_B = cv2.imread(im_B_path)
                    if im_A is None or im_B is None:
                        raise FileNotFoundError(f'Could not read image pair: {im_A_path}, {im_B_path}')
                
                    if method == 'dense':
                        kpts0, kpts1, conf = model_helper.match_dense(im_A, im_B, thr=matching_threshold, resize=1600)
                    elif method == 'lightglue':
                        kpts0, kpts1, conf = model_helper.match_lg(im_A, im_B, thr=matching_threshold, resize=1600)
                    elif method == 'sparse':
                        kpts0, kpts1, conf = model_helper.match(im_A, im_B, thr=matching_threshold, resize=1600)
                    else:
                        kpts0, kpts1, conf = model_helper.match_3rd_party(im_A, im_B, thr=matching_threshold, resize=1600, model=method)

                    im_A = Image.open(im_A_path)
                    w0, h0 = im_A.size
                    im_B = Image.open(im_B_path)
                    w1, h1 = im_B.size
                    coverage_size0, coverage_size1 = (w0, h0), (w1, h1)
                    if scale_intrinsics:
                        scale0 = 840 / max(w0, h0)
                        scale1 = 840 / max(w1, h1)
                        w0, h0 = scale0 * w0, scale0 * h0
                        w1, h1 = scale1 * w1, scale1 * h1
                        K0, K1 = K0.copy(), K1.copy()
                        K0[:2] = K0[:2] * scale0
                        K1[:2] = K1[:2] * scale1
                    
                        
                    threshold = 0.5
                    if eval_seed is not None:
                        key = f'{im_paths[idx0]}|{im_paths[idx1]}'
                        pair_seed = (int(hashlib.sha256(key.encode()).hexdigest()[:8],16)+eval_seed) % (2**31-1)
                        cv2.setRNGSeed(pair_seed)
                    ret = None
                    if calibrated:
                        norm_threshold = threshold / (np.mean(np.abs(K0[:2, :2])) + np.mean(np.abs(K1[:2, :2])))
                        ret = estimate_pose(
                            kpts0,
                            kpts1,
                            K0,
                            K1,
                            norm_threshold,
                            conf=0.99999,
                            estimator=pose_estimator,
                        )
                    # Evaluate all matches against GT, including failed pose estimates.
                    epi_errs = compute_symmetrical_epipolar_errors(
                        T0_to_1, kpts0, kpts1, K0, K1, device='cpu')
                    mask = None
                    if ret is not None:
                        R_est, t_est, mask = ret
                        T0_to_1_est = np.concatenate((R_est, t_est), axis=-1)  #
                        T0_to_1 = np.concatenate((R, t[:,None]), axis=-1)
                        e_t, e_R = compute_pose_error(T0_to_1_est, R, t)
                        
                        if pairind % plot_every_iter == 0 and plot:

                            plot_dir = Path(output_dir)/'plots' if output_dir is not None else Path(f'outputs/mega_1500/{model_name}_{method}_{pose_estimator}')
                            plot_dir.mkdir(parents=True, exist_ok=True)
                            name = str(plot_dir/f'{scene_name}_{pairind}.png')
                            _make_evaluation_figure(im_A, im_B, kpts0, kpts1, epi_errs, e_t, e_R, path=name, epi_threshold=epi_threshold)
                        e_pose = max(e_t, e_R)
                    else:
                        e_t, e_R = np.inf, np.inf
                        e_pose = max(e_t, e_R)
                        
                    record = pair_record(scene_name, pairind, im_paths[idx0], im_paths[idx1],
                                         epi_errs.cpu().numpy(), mask, e_t, e_R, ret is not None,
                                         epi_threshold=epi_threshold, points0=kpts0, points1=kpts1,
                                         image_size0=coverage_size0, image_size1=coverage_size1,
                                         coverage_grid_size=coverage_grid_size)
                    records.append(record)
                    # Nonfinite estimated errors count as failures, never dropped from AUC.
                    e_t, e_R, e_pose = record['translation_error_deg'], record['rotation_error_deg'], record['pose_error_deg']
                    tot_e_t.append(e_t)
                    tot_e_R.append(e_R)
                    tot_e_pose.append(e_pose)
                    
            if not records:
                raise ValueError('No image pairs in benchmark indices')
            tot_e_pose = np.array(tot_e_pose)
            auc = pose_auc(tot_e_pose, thresholds)
            acc_5 = (tot_e_pose < 5).mean()
            acc_10 = (tot_e_pose < 10).mean()
            acc_15 = (tot_e_pose < 15).mean()
            acc_20 = (tot_e_pose < 20).mean()
            map_5 = acc_5
            map_10 = np.mean([acc_5, acc_10])
            map_20 = np.mean([acc_5, acc_10, acc_15, acc_20])
            print(f"{model_name} auc: {auc}")
            if output_dir is not None:
                report_metadata = dict(metadata or {})
                report_metadata.update(data_root=str(data_root), scene_names=list(self.scene_names),
                    method=method, pose_estimator=pose_estimator, eval_seed=eval_seed, max_pairs=max_pairs,
                    epi_threshold=epi_threshold, matching_threshold=matching_threshold, resize=1600,
                    scale_intrinsics=scale_intrinsics, calibrated=calibrated,
                    pose_pixel_threshold=0.5, pose_confidence=0.99999,
                    torch_version=torch.__version__, opencv_version=cv2.__version__,
                    inlier_definition='mask returned by pose estimator; not GT geometric correctness',
                    geometric_precision_definition='GT squared symmetric epipolar distance < epi_threshold',
                    coverage_grid_size=coverage_grid_size)
                export_report(output_dir, records, report_metadata)
            return {
                "auc_5": auc[0],
                "auc_10": auc[1],
                "auc_20": auc[2],
                "map_5": map_5,
                "map_10": map_10,
                "map_20": map_20,
            }
            
            
def parse_arguments():
    parser = argparse.ArgumentParser(description="Testing script.")
    
    parser.add_argument("--data_root", type=str, default="./data/megadepth_test_1500", help="Path to the MegaDepth dataset.")

    parser.add_argument("--weights", type=str, default="./weights/rdd.pth", help="Path to the model checkpoint.")

    parser.add_argument("--plot", action="store_true", help="Whether to plot the results.")

    parser.add_argument("--method", type=str, default="sparse", help="Method for matching.")

    parser.add_argument("--pose_estimator", type=str, default="opencv", choices=["opencv", "poselib"], help="Pose estimator backend.")

    parser.add_argument("--config", type=str, default=None, help="Path to the model config.")
    
    parser.add_argument('--output-dir', type=Path, help='New directory for pair diagnostics and summaries; never overwritten.')
    parser.add_argument('--epi-threshold', type=float, default=1e-4, help='GT squared symmetric epipolar distance threshold, not pixel units.')
    parser.add_argument('--eval-seed', type=int, default=None, help='Optional per-pair OpenCV RNG seed; use the same value for A/B.')
    parser.add_argument('--coverage-grid-size', type=int, default=8,
                        help='Grid size for match/inlier spatial-coverage diagnostics.')
    args = parser.parse_args()
    if args.output_dir is not None and args.output_dir.exists():
        parser.error(f'Output already exists: {args.output_dir}; choose a new directory.')
    if not np.isfinite(args.epi_threshold) or args.epi_threshold <= 0:
        parser.error('--epi-threshold must be finite and positive')
    if args.coverage_grid_size < 1:
        parser.error('--coverage-grid-size must be positive')
    return args

if __name__ == "__main__":
    args = parse_arguments()
    from src.RDD_helper import RDD_helper
    from src.RDD import build
    if not os.path.exists('outputs'):
        os.makedirs('outputs')

    if not os.path.exists(f'outputs/mega_1500'):
        os.makedirs(f'outputs/mega_1500')

    model = build(config=args.config, weights=args.weights)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model.to(device)
    benchmark = MegaDepthPoseMNNBenchmark(data_root=args.data_root)
    model.eval()
    model_helper = RDD_helper(model)
    with torch.no_grad():
        method = args.method
        def file_hash(path):
            h = hashlib.sha256()
            with open(path, 'rb') as f:
                for block in iter(lambda:f.read(1024*1024), b''):
                    h.update(block)
            return h.hexdigest()
        metadata = dict(weights=str(args.weights), config=args.config, device=str(device),
                        weights_sha256=file_hash(args.weights),
                        indices_sha256={name:file_hash(Path(args.data_root)/name) for name in benchmark.scene_names},
                        config_sha256=file_hash(args.config) if args.config else None,
                        top_k=model.top_k, detection_threshold=model.detection_threshold)
        out = benchmark.benchmark(model_helper, model_name='RDD', plot_every_iter=1,
                                  plot=args.plot, method=method, pose_estimator=args.pose_estimator,
                                  output_dir=args.output_dir, epi_threshold=args.epi_threshold,
                                  eval_seed=args.eval_seed, metadata=metadata,
                                  coverage_grid_size=args.coverage_grid_size)
        result_path = (args.output_dir/'result.txt') if args.output_dir else f'outputs/mega_1500/RDD_{method}_{args.pose_estimator}.txt'
        with open(result_path, 'w') as f:
            f.write(str(out))
