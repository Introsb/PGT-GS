"""Local viewpoint perturbation around training cameras."""
import math
from typing import Iterator, List

import numpy as np
import torch

from scene.cameras import MiniCam
from utils.graphics_utils import getProjectionMatrix, getWorld2View2


class NovelCamera(MiniCam):
    def __init__(
        self,
        width,
        height,
        fovy,
        fovx,
        znear,
        zfar,
        world_view_transform,
        full_proj_transform,
        R=None,
        T=None,
        projection_matrix=None,
    ):
        super().__init__(
            width, height, fovy, fovx, znear, zfar, world_view_transform, full_proj_transform
        )
        self.image_name = "novel"
        self.alpha_mask = None
        self.R = R
        self.T = T
        self.projection_matrix = projection_matrix


def _rotation_x(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[1.0, 0.0, 0.0], [0.0, c, -s], [0.0, s, c]], dtype=np.float32)


def _rotation_y(theta: float) -> np.ndarray:
    c, s = math.cos(theta), math.sin(theta)
    return np.array([[c, 0.0, s], [0.0, 1.0, 0.0], [-s, 0.0, c]], dtype=np.float32)


def _build_camera_from_rt(template_cam, R: np.ndarray, T: np.ndarray) -> NovelCamera:
    wvt = torch.tensor(getWorld2View2(R, T), dtype=torch.float32).transpose(0, 1).cuda()
    proj = (
        getProjectionMatrix(
            znear=template_cam.znear,
            zfar=template_cam.zfar,
            fovX=template_cam.FoVx,
            fovY=template_cam.FoVy,
        )
        .transpose(0, 1)
        .cuda()
    )
    fpt = wvt.unsqueeze(0).bmm(proj.unsqueeze(0)).squeeze(0)
    return NovelCamera(
        template_cam.image_width,
        template_cam.image_height,
        template_cam.FoVy,
        template_cam.FoVx,
        template_cam.znear,
        template_cam.zfar,
        wvt,
        fpt,
        R=R,
        T=T,
        projection_matrix=proj,
    )


def novel_cameras(
    anchor,
    step: int,
    extent: float,
    trans_scale: float = 0.01,
    rot_deg: float = 2.0,
) -> Iterator[NovelCamera]:
    rng = np.random.default_rng(step)
    distance = extent * trans_scale
    rotation = math.radians(rot_deg)
    center = -anchor.R @ anchor.T
    for sign_x, sign_y in ((-1, -1), (-1, 1), (1, -1), (1, 1)):
        dx = sign_x * rng.uniform(0.5, 1.0)
        dy = sign_y * rng.uniform(0.5, 1.0)
        dz = rng.uniform(-0.2, 0.2)
        local_offset = np.array([dx, dy, dz], dtype=np.float32) * distance
        novel_center = center + anchor.R @ local_offset
        delta_rot = _rotation_y(-dx * rotation) @ _rotation_x(dy * rotation)
        rot = anchor.R @ delta_rot
        yield _build_camera_from_rt(anchor, rot, -rot.T @ novel_center)


def opposite_views(anchor, iteration: int, extent: float) -> List[NovelCamera]:
    candidates = list(novel_cameras(anchor, iteration, extent))
    offsets = (0, 3) if iteration % 4 < 2 else (1, 2)
    return [candidates[i] for i in offsets]
