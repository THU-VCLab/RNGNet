"""Test script for RNGNet.

Usage:
    python test.py --mode centers --num-centers 512
    python test.py --mode heatmap
    python test.py --mode click
    python test.py --benchmark --mode heatmap --num-runs 100
    python test.py --mode heatmap --vis --save viz.png
    python test.py --mode heatmap --vis3d  # 3D visualization with Open3D

Benchmark format follows demo.py: avg time == XX ms
"""
import argparse
import random
import time
import numpy as np
import torch
from PIL import Image
from RNGNet import RngNet, get_camera_intrinsic, Grasp, GraspGroup


def load_data(rgb_path, depth_path, num_centers=512, seed=42):
    """Load RGB-D images and create scene point cloud."""
    depth = np.array(Image.open(depth_path)).astype(np.float32)
    rgb = np.array(Image.open(rgb_path)) / 255.0  # Normalize to [0, 1]
    depth = np.clip(depth, 0, 1000)
    H, W = depth.shape

    # Create scene points
    intrinsics = get_camera_intrinsic('realsense')
    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    ymap, xmap = torch.meshgrid(torch.arange(H),
                                torch.arange(W),
                                indexing='ij')
    points_x = (xmap - cx) / fx
    points_y = (ymap - cy) / fy

    depth_t = torch.from_numpy(depth).T[None].cuda()
    z = depth_t.squeeze().T / 1000.0
    x = points_x.cuda() * z
    y = points_y.cuda() * z

    rgb_t = torch.from_numpy(rgb).float().permute(2, 1, 0)[None].cuda()
    rgb_permuted = rgb_t.squeeze().permute(2, 1, 0)
    scene_points = torch.cat([torch.stack([x, y, z], dim=-1), rgb_permuted],
                             dim=-1).reshape(-1, 6)

    # Sample centers
    mask = (depth_t.squeeze().T > 0)
    v_idx, u_idx = torch.where(mask)
    n = min(num_centers, len(v_idx))
    random.seed(seed)
    indices = random.sample(range(len(v_idx)), n)
    centers = torch.stack([u_idx[indices], v_idx[indices]],
                          dim=1).cpu().numpy()

    # Scale centers from original resolution (1280, 720) to input size (640, 360)
    # This is needed because infer_from_rgbd_centers expects centers in input space
    scale_x = 640.0 / W  # 640/1280 = 0.5
    scale_y = 360.0 / H  # 360/720 = 0.5
    centers = (centers * np.array([scale_x, scale_y])).astype(np.int32)

    return (rgb_t.squeeze().permute(2, 1, 0).cpu().numpy(),
            depth_t.squeeze().T.cpu().numpy(), centers,
            scene_points.cpu().numpy().astype(np.float32), intrinsics)


def benchmark(detector,
              rgb,
              depth,
              centers,
              num_runs=100,
              warmup=10,
              mode='heatmap'):
    """Run performance benchmark following demo.py style.

    Args:
        detector: RngNet detector
        rgb: RGB image
        depth: Depth image
        centers: 2D centers (for centers mode)
        num_runs: Number of benchmark runs (default: 100, same as demo.py)
        warmup: Number of warmup runs (default: 10)
        mode: 'heatmap' or 'centers'
    """
    print('\nWarmup...')
    for _ in range(warmup):
        if mode == 'heatmap':
            detector.infer_from_rgbd_heatmap(rgb, depth)
        else:
            detector.infer_from_rgbd_centers(rgb, depth, centers[:10])
        torch.cuda.synchronize()

    print(f'Benchmarking {num_runs} runs ({mode} mode)...')
    start = time.time()
    for _ in range(num_runs):
        if mode == 'heatmap':
            detector.infer_from_rgbd_heatmap(rgb, depth)
        else:
            detector.infer_from_rgbd_centers(rgb, depth, centers)
        torch.cuda.synchronize()

    avg_time_ms = (time.time() - start) / num_runs * 1000
    print(f'avg time == {avg_time_ms:.2f} ms')


def visualize_grasps(rgb,
                     depth,
                     pred_gg,
                     intrinsics,
                     output_path=None,
                     top_k=20):
    """Visualize detected grasps on RGB image.

    Args:
        rgb: (H, W, 3) numpy array
        depth: (H, W) numpy array
        pred_gg: GraspGroup with detections
        intrinsics: (3, 3) camera intrinsics
        output_path: Path to save visualization (if None, display)
        top_k: Number of top grasps to visualize
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Warning: matplotlib not installed, skipping visualization')
        print('Install with: pip install matplotlib')
        return

    if len(pred_gg) == 0:
        print('No grasps to visualize')
        return

    fx, fy = intrinsics[0, 0], intrinsics[1, 1]
    cx, cy = intrinsics[0, 2], intrinsics[1, 2]

    # Get top K grasps by score
    if len(pred_gg) > top_k:
        top_indices = np.argsort(pred_gg.scores)[-top_k:][::-1]
    else:
        top_indices = range(len(pred_gg))

    # Create figure
    fig, axes = plt.subplots(1, 2, figsize=(16, 6))

    # RGB image with grasp centers
    ax1 = axes[0]
    ax1.imshow(rgb)
    ax1.set_title(f'Detected Grasps (Top {len(top_indices)})')

    # Project 3D grasp centers to 2D
    for i in top_indices:
        grasp = pred_gg[i]
        trans = grasp.translation
        score = grasp.score

        # Project to 2D
        x_2d = trans[0] / trans[2] * fx + cx
        y_2d = trans[1] / trans[2] * fy + cy

        # Color by score (red=high, blue=low)
        color = plt.cm.RdYlGn(score)
        size = 50 + score * 200  # Size proportional to score

        ax1.scatter(x_2d,
                    y_2d,
                    c=[color],
                    s=size,
                    alpha=0.7,
                    edgecolors='black',
                    linewidths=1)
        ax1.text(x_2d + 10,
                 y_2d - 10,
                 f'{score:.2f}',
                 fontsize=8,
                 color='white',
                 bbox=dict(boxstyle='round', facecolor='black', alpha=0.5))

    ax1.axis('off')

    # Depth image
    ax2 = axes[1]
    im = ax2.imshow(depth, cmap='jet', vmin=0, vmax=1000)
    ax2.set_title('Depth Map (mm)')
    plt.colorbar(im, ax=ax2, fraction=0.046, pad=0.04)
    ax2.axis('off')

    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f'  Visualization saved to: {output_path}')


def visualize_2d_centers(rgb,
                         centers_2d,
                         output_path=None,
                         title='2D Grasp Centers'):
    """Visualize 2D grasp centers on RGB image.

    Args:
        rgb: (H, W, 3) numpy array
        centers_2d: (N, 2) numpy array of 2D centers [u, v]
        output_path: Path to save visualization (if None, display)
        title: Title for the plot
    """
    try:
        import matplotlib.pyplot as plt
    except ImportError:
        print('Warning: matplotlib not installed, skipping visualization')
        return

    if centers_2d is None or len(centers_2d) == 0:
        print('No 2D centers to visualize')
        return

    # Scale centers from input resolution (640, 360) to original resolution (1280, 720)
    scale_x = 1280.0 / 640.0
    scale_y = 720.0 / 360.0
    centers_scaled = centers_2d * np.array([scale_x, scale_y])

    fig, ax = plt.subplots(1, 1, figsize=(12, 8))
    ax.imshow(rgb)
    ax.scatter(centers_scaled[:, 0],
               centers_scaled[:, 1],
               c='red',
               s=100,
               marker='x',
               linewidths=2,
               label=f'{len(centers_2d)} centers')
    ax.set_title(f'{title} ({len(centers_2d)} centers)')
    ax.legend(loc='upper right')
    ax.axis('off')
    plt.tight_layout()

    if output_path:
        plt.savefig(output_path, dpi=150, bbox_inches='tight')
        print(f'  2D Centers visualization saved to: {output_path}')
    else:
        plt.show()
    plt.close()


def visualize_grasps_open3d(rgb,
                            depth,
                            pred_gg,
                            intrinsics,
                            scene_points=None,
                            scale=None):
    """Visualize detected grasps in 3D using Open3D - exactly matching RegionNormalizedGrasp/demo.py style.

    Reference: RegionNormalizedGrasp/demo.py lines 324-334
    """
    try:
        import open3d as o3d
    except ImportError:
        print('Warning: Open3D not installed, skipping 3D visualization')
        print('Install with: pip install open3d')
        return

    if len(pred_gg) == 0:
        print('No grasps to visualize')
        return

    # Default scale (anchor_w / 60)
    if scale is None:
        scale = 60.0 / 60.0

    # Following demo.py line 326-328 exactly:
    # grasp_geo = pred_gg.to_open3d_geometry_list(scale=args.anchor_w / 60)
    print('pred grasp num ==', len(pred_gg))
    grasp_geo = pred_gg.to_open3d_geometry_list(scale=scale)

    # Following demo.py line 329-333 exactly:
    # points = view_points[..., :3].cpu().numpy().squeeze()
    # colors = view_points[..., 3:6].cpu().numpy().squeeze()
    if scene_points is not None:
        points = scene_points[:, :3]
        colors = scene_points[:, 3:6] if scene_points.shape[
            1] >= 6 else np.zeros_like(points)
    else:
        # Create scene points from depth (matching PointCloudHelper logic)
        H, W = depth.shape
        fx, fy = intrinsics[0, 0], intrinsics[1, 1]
        cx, cy = intrinsics[0, 2], intrinsics[1, 2]

        # Note: demo.py uses pre-calculated points_x/y from PointCloudHelper
        # Here we compute on-the-fly
        ymap, xmap = np.meshgrid(np.arange(H), np.arange(W), indexing='ij')
        z = depth / 1000.0
        x = (xmap - cx) / fx * z
        y = (ymap - cy) / fy * z

        points = np.stack([x, y, z], axis=-1).reshape(-1, 3)
        colors = rgb.reshape(-1, 3)

        # Filter invalid points
        valid = (points[:, 2] > 0.1) & (points[:, 2] < 2.0)
        points = points[valid]
        colors = colors[valid]

    # Build geometries
    vispc = o3d.geometry.PointCloud()
    vispc.points = o3d.utility.Vector3dVector(points)
    vispc.colors = o3d.utility.Vector3dVector(colors)

    o3d.visualization.draw_geometries([vispc] + grasp_geo)


def main():
    parser = argparse.ArgumentParser(description='RNGNet Test')
    parser.add_argument('--rgb', default='0_rgb.png')
    parser.add_argument('--depth', default='0_depth.png')
    parser.add_argument('--mode',
                        default='centers',
                        choices=['centers', 'heatmap', 'click'])
    parser.add_argument('--num-centers', type=int, default=48)
    parser.add_argument('--benchmark',
                        action='store_true',
                        help='Run performance benchmark')
    parser.add_argument(
        '--num-runs',
        type=int,
        default=100,
        help='Number of benchmark runs (default: 100, same as demo.py)')
    parser.add_argument('--vis',
                        action='store_true',
                        help='Visualize detection results (2D)')
    parser.add_argument('--vis3d',
                        action='store_true',
                        help='Visualize detection results in 3D (Open3D)')
    parser.add_argument('--save',
                        type=str,
                        default=None,
                        help='Path to save 2D visualization (e.g., viz.png)')
    parser.add_argument('--top-k',
                        type=int,
                        default=20,
                        help='Number of top grasps to visualize')
    parser.add_argument(
        '--camera',
        type=str,
        default='realsense',
        choices=['realsense', 'kinect'],
        help='Camera type for auto-loading checkpoint and intrinsics')
    parser.add_argument(
        '--checkpoint',
        type=str,
        default=None,
        help='Path to checkpoint file (overrides auto-detection)')
    # Post-processing options
    parser.add_argument(
        '--score-thresh',
        type=float,
        default=None,
        help='Score threshold for grasp filtering (default: none, keep all)')
    parser.add_argument(
        '--nms',
        action='store_true',
        help='Run Non-Maximum Suppression')
    parser.add_argument(
        '--nms-trans',
        type=float,
        default=0.03,
        help='NMS translation threshold in meters (default: 0.03)')
    parser.add_argument(
        '--nms-rot',
        type=float,
        default=30.0,
        help='NMS rotation threshold in degrees (default: 30)')
    parser.add_argument(
        '--max-grasps',
        type=int,
        default=None,
        help='Maximum number of grasps to keep after post-processing')
    parser.add_argument(
        '--collision-detect',
        action='store_true',
        help='Run collision detection against scene point cloud')
    args = parser.parse_args()

    # Load data
    print('Loading data...')
    rgb, depth, centers, scene_points, intrinsics = load_data(
        args.rgb, args.depth, args.num_centers)
    print(f'  Image: {depth.shape}, Centers: {len(centers)}')

    # Show which module file is being used (py or compiled .so)
    import RNGNet as _rngnet_module
    print(f'  Module: {_rngnet_module.__file__}')

    # Initialize detector
    print('\nInitializing RNGNet...')
    detector = RngNet(checkpoint_path=args.checkpoint,
                      intrinsics=intrinsics,
                      use_anchornet=(args.mode == 'heatmap'),
                      camera=args.camera)
    print(f'  Checkpoint: {detector.checkpoint_path}')

    # Run test
    pred_gg = None

    if args.benchmark:
        benchmark(detector,
                  rgb,
                  depth,
                  centers,
                  num_runs=args.num_runs,
                  mode=args.mode)
    # Post-processing kwargs
    postprocess_kwargs = {}
    if args.collision_detect:
        postprocess_kwargs['scene_points'] = scene_points
    if args.score_thresh is not None:
        postprocess_kwargs['score_thresh'] = args.score_thresh
    if args.nms:
        postprocess_kwargs['nms_translation_thresh'] = args.nms_trans
        postprocess_kwargs['nms_rotation_thresh'] = args.nms_rot / 180.0 * np.pi
    if args.max_grasps is not None:
        postprocess_kwargs['max_grasps'] = args.max_grasps

    if args.mode == 'centers':
        print('\nTesting centers mode...')
        start = time.time()
        raw_gg, centers_2d = detector.infer_from_rgbd_centers(rgb,
                                                               depth,
                                                               centers,
                                                               return_2d=True)
        print(
            f'  Raw predicted: {len(raw_gg)} grasps, Time: {time.time()-start:.3f}s'
        )
        if len(raw_gg) > 0:
            print(f'  Best raw score: {raw_gg.scores.max():.3f}')

        # Post-process
        pred_gg = detector.postprocess(raw_gg, **postprocess_kwargs)
        print(f'  After post-process: {len(pred_gg)} grasps')

        # Visualize 2D centers
        centers_viz_path = args.save.replace(
            '.png', '_centers.png') if args.save else 'centers_2d.png'
        visualize_2d_centers(rgb,
                             centers_2d,
                             centers_viz_path,
                             title='Centers Mode - Input Centers')

    elif args.mode == 'heatmap':
        print('\nTesting heatmap mode...')
        start = time.time()
        raw_gg, centers_2d = detector.infer_from_rgbd_heatmap(rgb,
                                                               depth,
                                                               return_2d=True)
        print(
            f'  Raw predicted: {len(raw_gg)} grasps, Time: {time.time()-start:.3f}s'
        )
        if len(raw_gg) > 0:
            print(f'  Best raw score: {raw_gg.scores.max():.3f}')

        # Post-process
        pred_gg = detector.postprocess(raw_gg, **postprocess_kwargs)
        print(f'  After post-process: {len(pred_gg)} grasps')

        # Visualize 2D centers
        centers_viz_path = args.save.replace(
            '.png', '_centers.png') if args.save else 'heatmap_centers_2d.png'
        visualize_2d_centers(rgb,
                             centers_2d,
                             centers_viz_path,
                             title='Heatmap Mode - Detected Centers')
    elif args.mode == 'click':
        print('\nTesting click mode...')
        raw_gg, _ = detector.infer_from_rgbd_click(rgb, depth)
        print(f'  Raw predicted: {len(raw_gg)} grasps')
        if len(raw_gg) > 0:
            print(f'  Best raw score: {raw_gg.scores.max():.3f}')

        # Post-process
        pred_gg = detector.postprocess(raw_gg, **postprocess_kwargs)
        print(f'  After post-process: {len(pred_gg)} grasps')

    # Visualization
    if args.vis and pred_gg is not None and len(pred_gg) > 0:
        print('\nGenerating 2D visualization...')
        visualize_grasps(rgb, depth, pred_gg, intrinsics, args.save,
                         args.top_k)

    if args.vis3d and pred_gg is not None and len(pred_gg) > 0:
        print('\nGenerating 3D visualization...')
        visualize_grasps_open3d(rgb, depth, pred_gg, intrinsics, scene_points)

    print('\nDone!')


if __name__ == '__main__':
    main()
