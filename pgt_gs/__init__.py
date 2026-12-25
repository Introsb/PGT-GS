"""PGT-GS: Perceptual Gradient Transfer for Indoor 3D Gaussian Splatting."""

from pgt_gs.pgn import (
    ScalarScorePGN,
    build_vgg_lpips_teacher,
    distill_pgn_step,
    pullback_novel_patches,
)
from pgt_gs.pose_perturbation import novel_cameras, opposite_views
from pgt_gs.sampling import (
    PATCH_SIZE,
    PuzzleSimRiskSelector,
    patch_batch,
    risk_mixed_windows,
    uniform_windows,
)

__all__ = [
    "PATCH_SIZE",
    "PuzzleSimRiskSelector",
    "ScalarScorePGN",
    "build_vgg_lpips_teacher",
    "distill_pgn_step",
    "novel_cameras",
    "opposite_views",
    "patch_batch",
    "pullback_novel_patches",
    "risk_mixed_windows",
    "uniform_windows",
]
