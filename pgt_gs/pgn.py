"""Scalar-score Perceptual Gradient Network (PGN) and distillation helpers."""
from typing import List, Tuple

import torch
from torch import nn
from torch.nn import functional as F
from torchvision.models import VGG16_Weights, vgg16

from lpipsPyTorch.modules.lpips import LPIPS
from pgt_gs.sampling import patch_batch


class ScalarScorePGN(nn.Module):
    """RGB-conditioned perceptual gradient network."""

    BLOCK_RANGES = ((0, 5), (5, 10), (10, 17), (17, 24), (24, 31))

    def __init__(self, pretrained: bool = True, train_backbone: bool = True):
        super().__init__()
        weights = VGG16_Weights.IMAGENET1K_V1 if pretrained else None
        trunk = vgg16(weights=weights).features
        self.blocks = nn.ModuleList(trunk[i:j] for i, j in self.BLOCK_RANGES)
        self.blocks.requires_grad_(train_backbone)
        self.head = nn.Sequential(
            nn.Conv2d(1280, 128, kernel_size=3),
            nn.LeakyReLU(0.2),
            nn.Conv2d(128, 1, kernel_size=1),
        )
        self.register_buffer("mean", torch.tensor([0.485, 0.456, 0.406])[None, :, None, None])
        self.register_buffer("std", torch.tensor([0.229, 0.224, 0.225])[None, :, None, None])

    def encode(self, rgb: torch.Tensor) -> List[torch.Tensor]:
        features = []
        x = (rgb - self.mean) / self.std
        for block in self.blocks:
            x = block(x)
            features.append(F.adaptive_avg_pool2d(x, (16, 16)))
        return features

    def forward(self, patches: torch.Tensor) -> torch.Tensor:
        fused = torch.cat(self.encode(patches)[2:], dim=1)
        return self.head(fused).mean((1, 2, 3))


def build_vgg_lpips_teacher(device: str = "cuda") -> nn.Module:
    metric = LPIPS(net_type="vgg", version="0.1")
    return metric.requires_grad_(False).eval().to(device)


def distill_pgn_step(
    pgn: ScalarScorePGN,
    optimizer: torch.optim.Optimizer,
    rendered_rgb: torch.Tensor,
    windows: List[Tuple[int, int]],
    teacher_grad: torch.Tensor,
    microbatch: int = 16,
    eps: float = 1e-8,
) -> float:
    pred = patch_batch(rendered_rgb.detach().clamp(0.0, 1.0), windows)
    targets = patch_batch(-teacher_grad.detach(), windows)
    valid = targets.flatten(1).norm(dim=1) > eps
    count = int(valid.sum())
    if count == 0:
        return 0.0

    pgn.requires_grad_(True).train()
    optimizer.zero_grad(set_to_none=True)
    cosines = []
    for fake, direction, mask in zip(
        pred.split(microbatch), targets.split(microbatch), valid.split(microbatch)
    ):
        fake = fake.detach().requires_grad_(True)
        scores = pgn(fake)
        (sg,) = torch.autograd.grad(scores.sum(), fake, create_graph=True)
        cos = F.cosine_similarity(sg.flatten(1), direction.flatten(1), eps=eps)
        (((1.0 - cos) * mask).sum() / count).backward()
        cosines.append(cos.detach() * mask)

    optimizer.step()
    pgn.requires_grad_(False).eval()
    return float(torch.cat(cosines).sum() / count)


def pullback_novel_patches(
    pgn: ScalarScorePGN,
    novel_patches: torch.Tensor,
    transfer_weight: float,
    batch_size: int = 16,
    eps: float = 1e-8,
) -> None:
    gradients = []
    for part in novel_patches.detach().split(batch_size):
        part = part.requires_grad_(True)
        scores = pgn(part)
        (grad,) = torch.autograd.grad(-scores.sum(), part)
        norm = grad.flatten(1).norm(dim=1).clamp_min(eps)
        gradients.append(grad / norm.view(-1, 1, 1, 1))

    direction = torch.cat(gradients, dim=0) * (transfer_weight / len(novel_patches))
    novel_patches.backward(direction)
