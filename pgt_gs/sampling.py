"""Disjoint patch extraction and patch sampling utilities."""
import random
from typing import List, Optional, Tuple

import numpy as np
import torch
from torch.nn import functional as F

PATCH_SIZE = 128


def crop_patch(rgb: torch.Tensor, xy: Tuple[int, int], size: int = PATCH_SIZE) -> torch.Tensor:
    x, y = xy
    return rgb[:, y : y + size, x : x + size]


def patch_batch(
    rgb: torch.Tensor, windows: List[Tuple[int, int]], size: int = PATCH_SIZE
) -> torch.Tensor:
    return torch.stack([crop_patch(rgb, xy, size=size) for xy in windows], dim=0)


def disjoint_grid(height: int, width: int, size: int = PATCH_SIZE) -> List[Tuple[int, int]]:
    return [
        (x, y)
        for y in range(0, height - size + 1, size)
        for x in range(0, width - size + 1, size)
    ]


def uniform_windows(
    height: int, width: int, count: int, rng: random.Random, size: int = PATCH_SIZE
) -> List[Tuple[int, int]]:
    grid = disjoint_grid(height, width, size=size)
    return rng.sample(grid, min(count, len(grid)))


class PuzzleSimRiskSelector:
    """Optional risk-aware patch scorer using PuzzleSim."""

    def __init__(self, scene, num_refs: int = 4, resize: Tuple[int, int] = (256, 256)):
        from puzzle_sim import PuzzleSim
        from puzzle_sim.adapters import get_feature_extractor

        self._puzzle_sim_cls = PuzzleSim
        self.num_refs = num_refs
        self.resize = resize
        self.cameras = sorted(scene.getTrainCameras(), key=lambda cam: cam.image_name)
        self.centers = np.stack([cam.camera_center.cpu().numpy() for cam in self.cameras])
        self.backbone = get_feature_extractor("squeeze")

    @torch.no_grad()
    def risk(self, cam, rgb: torch.Tensor, exclude: Optional[str] = None) -> np.ndarray:
        keep = [i for i, c in enumerate(self.cameras) if c.image_name != exclude]
        dists = np.linalg.norm(
            self.centers[keep] - cam.camera_center.cpu().numpy(), axis=1
        )
        refs = [self.cameras[keep[i]] for i in np.argsort(dists)[: self.num_refs]]
        photos = torch.stack(
            [
                F.interpolate(
                    c.original_image[None].cuda(),
                    size=self.resize,
                    mode="bilinear",
                    align_corners=False,
                )[0]
                for c in refs
            ]
        )
        score = self._puzzle_sim_cls(
            photos, net_type=self.backbone, resize=self.resize, backend="torch"
        )(rgb.clamp(0.0, 1.0))
        return (1.0 - score).cpu().numpy()


def risk_mixed_windows(
    selector: Optional[PuzzleSimRiskSelector],
    camera,
    image: torch.Tensor,
    rng: random.Random,
    count: int,
    *,
    exclude_query: bool = True,
    size: int = PATCH_SIZE,
) -> List[Tuple[int, int]]:
    h, w = image.shape[1], image.shape[2]
    if selector is None:
        return uniform_windows(h, w, count, rng, size=size)

    risk = selector.risk(camera, image, exclude=camera.image_name if exclude_query else None)
    grid = disjoint_grid(h, w, size=size)
    count = min(count, len(grid))
    half = count // 2
    ranked = sorted(
        grid, key=lambda xy: -float(risk[xy[1] : xy[1] + size, xy[0] : xy[0] + size].mean())
    )
    top_risk = ranked[:half]
    rest = ranked[half:]
    return top_risk + rng.sample(rest, count - half)
