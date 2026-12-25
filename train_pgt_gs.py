"""Training script for PGT-GS (Perceptual Gradient Transfer for Indoor 3DGS)."""
import argparse
import random
import sys
from pathlib import Path

import numpy as np
import torch
from tqdm import tqdm

from arguments import ModelParams, OptimizationParams, PipelineParams
from fused_ssim import fused_ssim
from gaussian_renderer import render
from pgt_gs.pgn import (
    ScalarScorePGN,
    build_vgg_lpips_teacher,
    distill_pgn_step,
    pullback_novel_patches,
)
from pgt_gs.pose_perturbation import opposite_views
from pgt_gs.sampling import (
    PuzzleSimRiskSelector,
    patch_batch,
    risk_mixed_windows,
    uniform_windows,
)
from scene import GaussianModel, Scene
from utils.general_utils import safe_state


def _sample_novel_patches(
    camera,
    step: int,
    extent: float,
    gaussians: GaussianModel,
    pipe: PipelineParams,
    bg: torch.Tensor,
    rng: random.Random,
    patches_per_view: int,
    selector=None,
) -> torch.Tensor:
    patches = []
    for novel_cam in opposite_views(camera, step, extent):
        rgb = render(novel_cam, gaussians, pipe, bg)["render"].clamp(0.0, 1.0)
        h, w = rgb.shape[1], rgb.shape[2]
        if selector is not None:
            wins = risk_mixed_windows(
                selector, novel_cam, rgb.detach(), rng, patches_per_view, exclude_query=False
            )
        else:
            wins = uniform_windows(h, w, patches_per_view, rng)
        patches.append(patch_batch(rgb, wins))
    return torch.cat(patches, dim=0)


def train(dataset: ModelParams, opt: OptimizationParams, pipe: PipelineParams, args) -> None:
    out_dir = Path(dataset.model_path)
    out_dir.mkdir(parents=True, exist_ok=True)

    gaussians = GaussianModel(dataset.sh_degree, opt.optimizer_type)
    scene = Scene(dataset, gaussians)
    gaussians.training_setup(opt)

    bg_color = [1.0, 1.0, 1.0] if dataset.white_background else [0.0, 0.0, 0.0]
    background = torch.tensor(bg_color, dtype=torch.float32, device="cuda")

    teacher_lpips = build_vgg_lpips_teacher(device="cuda")
    pgn = ScalarScorePGN(pretrained=True, train_backbone=True).cuda()
    pgn_optimizer = torch.optim.Adam(pgn.parameters(), lr=args.pgn_lr, betas=(0.0, 0.9))
    pgn.requires_grad_(False).eval()

    selector = None
    rng = random.Random(args.seed)
    viewpoint_stack = None

    for step in tqdm(range(1, opt.iterations + 1), desc="Training"):
        gaussians.update_learning_rate(step)
        if step % 1000 == 0:
            gaussians.oneupSHdegree()

        if step == args.pgn_start_iter + 1 and args.use_risk_sampling:
            try:
                selector = PuzzleSimRiskSelector(scene)
            except ImportError:
                selector = None

        if step == args.freeze_iter + 1:
            selector = None
            pgn.requires_grad_(False).eval()

        if not viewpoint_stack:
            viewpoint_stack = scene.getTrainCameras().copy()
        camera = viewpoint_stack.pop(random.randrange(len(viewpoint_stack)))

        bg = torch.rand(3, device="cuda") if opt.random_background else background
        render_pkg = render(camera, gaussians, pipe, bg, use_trained_exp=dataset.train_test_exp)
        image = render_pkg["render"]
        if camera.alpha_mask is not None:
            image = image * camera.alpha_mask.cuda()
        gt_image = camera.original_image.cuda()

        l1_loss = (image - gt_image).abs().mean()
        ssim_loss = 1.0 - fused_ssim(image[None], gt_image[None])
        recon_loss = (1.0 - opt.lambda_dssim) * l1_loss + opt.lambda_dssim * ssim_loss

        gaussians.optimizer.zero_grad(set_to_none=True)
        gaussians.exposure_optimizer.zero_grad(set_to_none=True)

        use_lpips = step >= args.lpips_start_iter
        in_stage2 = args.pgn_start_iter < step <= args.freeze_iter
        in_stage3 = step > args.freeze_iter
        do_distill = in_stage2 and (step % 4 == 1)

        clamped = image.clamp(0.0, 1.0)
        if use_lpips and do_distill:
            lp_in = clamped.detach().requires_grad_(True)
            lp_val = teacher_lpips(lp_in[None] * 2.0 - 1.0, gt_image[None] * 2.0 - 1.0).mean()
            (teacher_grad,) = torch.autograd.grad(lp_val, lp_in)
            torch.autograd.backward((recon_loss, clamped), (None, args.lambda_lpips * teacher_grad))

            t_wins = risk_mixed_windows(
                selector, camera, image.detach(), rng, args.patches_per_view, exclude_query=True
            )
            distill_pgn_step(pgn, pgn_optimizer, image, t_wins, teacher_grad)
        elif use_lpips:
            lp_val = teacher_lpips(clamped[None] * 2.0 - 1.0, gt_image[None] * 2.0 - 1.0).mean()
            (recon_loss + args.lambda_lpips * lp_val).backward()
        else:
            recon_loss.backward()

        if in_stage2 and (step % 4 == 0):
            novel_patches = _sample_novel_patches(
                camera, step, scene.cameras_extent, gaussians, pipe, bg, rng,
                args.patches_per_view, selector=selector,
            )
            pullback_novel_patches(pgn, novel_patches, args.lambda_nv)
        elif in_stage3 and (step % 2 == 0):
            novel_patches = _sample_novel_patches(
                camera, step, scene.cameras_extent, gaussians, pipe, bg, rng,
                args.patches_per_view, selector=None,
            )
            pullback_novel_patches(pgn, novel_patches, args.lambda_nv)

        with torch.no_grad():
            if step < opt.densify_until_iter:
                vs = render_pkg["viewspace_points"]
                radii = render_pkg["radii"]
                vf = render_pkg["visibility_filter"]
                gaussians.max_radii2D[vf] = torch.max(gaussians.max_radii2D[vf], radii[vf])
                gaussians.add_densification_stats(vs, vf)
                if step > opt.densify_from_iter and step % opt.densification_interval == 0:
                    size_threshold = 20 if step > opt.opacity_reset_interval else None
                    gaussians.densify_and_prune(
                        opt.densify_grad_threshold, 0.005, scene.cameras_extent, size_threshold, radii
                    )
                if step % opt.opacity_reset_interval == 0 or (
                    dataset.white_background and step == opt.densify_from_iter
                ):
                    gaussians.reset_opacity()

        gaussians.optimizer.step()
        gaussians.exposure_optimizer.step()

        if step in args.save_iterations:
            scene.save(step)

    if opt.iterations not in args.save_iterations:
        scene.save(opt.iterations)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Train PGT-GS")
    lp = ModelParams(parser)
    op = OptimizationParams(parser)
    pp = PipelineParams(parser)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--lpips_start_iter", type=int, default=3000)
    parser.add_argument("--pgn_start_iter", type=int, default=5000)
    parser.add_argument("--freeze_iter", type=int, default=15000)
    parser.add_argument("--pgn_lr", type=float, default=1e-4)
    parser.add_argument("--lambda_lpips", type=float, default=0.1)
    parser.add_argument("--lambda_nv", type=float, default=0.01)
    parser.add_argument("--patches_per_view", type=int, default=16)
    parser.add_argument("--use_risk_sampling", action="store_true")
    parser.add_argument("--save_iterations", nargs="+", type=int, default=[30000])
    parser.add_argument("--quiet", action="store_true")
    args = parser.parse_args(sys.argv[1:])

    random.seed(args.seed)
    np.random.seed(args.seed)
    torch.manual_seed(args.seed)
    safe_state(args.quiet)
    train(lp.extract(args), op.extract(args), pp.extract(args), args)
