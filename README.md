# PGT-GS: Perceptual Gradient Transfer for Indoor 3D Gaussian Splatting

PyTorch implementation of **PGT-GS**, a training-time perceptual gradient transfer framework for indoor 3D Gaussian Splatting (3DGS).

PGT-GS distills observed-view perceptual gradients into a scene-specific Perceptual Gradient Network (PGN) during training and transfers predicted descent directions to locally perturbed viewpoints without target-view photographs or render-time network overhead.

## Installation

```bash
conda env create -f environment.yml
conda activate pgt-gs
pip install torch torchvision --index-url https://download.pytorch.org/whl/cu121
```

Build the standard 3DGS CUDA extensions:

```bash
git clone https://github.com/graphdeco-inria/diff-gaussian-rasterization.git --branch dr_aa submodules/diff-gaussian-rasterization
git clone https://gitlab.inria.fr/bkerbl/simple-knn.git submodules/simple-knn
git clone https://github.com/rahul-goel/fused-ssim.git submodules/fused-ssim

pip install --no-build-isolation submodules/diff-gaussian-rasterization submodules/simple-knn submodules/fused-ssim
```

## Usage

### Training

```bash
python train_pgt_gs.py -s /path/to/scene -m outputs/scene_pgt_gs --eval
```

### Rendering

PGN is discarded after training; inference uses standard 3DGS rendering:

```bash
python render.py -m outputs/scene_pgt_gs --iteration 30000
```

## Acknowledgements

Built upon [3D Gaussian Splatting](https://github.com/graphdeco-inria/gaussian-splatting) and [fused-ssim](https://github.com/rahul-goel/fused-ssim).
