# CanDiffSR

**Canonical Observation-Anchored One-Step Diffusion for Remote Sensing Image Super-Resolution**

[![License: MIT](https://img.shields.io/badge/License-MIT-green.svg)](LICENSE)
[![PyTorch 2.7](https://img.shields.io/badge/PyTorch-2.7-EE4C2C)](https://pytorch.org/)
[![CI](https://github.com/LED-666/CanDiffSR/actions/workflows/ci.yml/badge.svg)](https://github.com/LED-666/CanDiffSR/actions/workflows/ci.yml)

Yide Liu, Qiaoyuan Liu, Hui Che, Zhouchang Chen, Chongzhuo Xiao, and Haijiang Sun

## Overview

CanDiffSR uses a clean low-resolution reference during training to canonicalize degraded observations in VAE latent space and DINOv3 visual space. At inference, SymmetricCoVA conditions a single Stable Diffusion 2.1-base UNet pass for ×4 remote sensing super-resolution.

![CanDiffSR Framework](assets/framework.png)

## Quantitative results

![Quantitative Comparison on AID and Zero-Shot DOTA](assets/table_main.png)

![OpenSR-Test Generalization and Inference Efficiency](assets/table_opensr_efficiency.png)

## Installation

```bash
python -m pip install torch==2.7.1 torchvision==0.22.1 --index-url https://download.pytorch.org/whl/cu128
python -m pip install .
```

## Pretrained weights

| Asset | Download | Local path |
|---|---|---|
| **Stable Diffusion 2.1-base** (`unet/` and `vae/` only) | [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-2-1-base) / [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base) | `preset/models/stable-diffusion-2-1-base/` |
| **DINOv3 ConvNeXt-Large** | [GitHub](https://github.com/facebookresearch/dinov3) / [Hugging Face](https://huggingface.co/facebook/dinov3-convnext-large-pretrain-lvd1689m) | `preset/models/dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth` |
| **CanDiffSR Pretrained Weights** (`candiffsr.pt`, ~44 MB) | [Baidu Netdisk](https://pan.baidu.com/s/1Lp_Mdq4SwWpmZArj689alA?pwd=k6bc) (code: `k6bc`) | `preset/models/candiffsr.pt` |

```bash
python scripts/check_setup.py --mode inference
```

## Inference

```bash
# Native 128×128 LR → 512×512 SR
python test_candiffsr.py --input_image /path/to/lr --output_dir outputs/sr

# Smaller patches, such as 121×121 NAIP
python test_candiffsr.py --input_image /path/to/naip --output_dir outputs/naip --allow_pad

# Large images
python test_candiffsr.py --input_image /path/to/large_lr --output_dir outputs/large_sr \
  --tile_size 512 --tile_overlap 64
```

## Evaluation

```bash
python scripts/evaluate.py --sr_dir outputs/sr --gt_dir /path/to/hr \
  --metrics psnr,ssim,lpips --output_json outputs/report.json --output_csv outputs/report.csv
```

## Training and resume

```bash
python -m pip install '.[train]'
python scripts/prepare_data.py --input_dir /path/to/hr --output preset/dataset/train_HR.txt
python train_candiffsr.py --train_hr_dir /path/to/hr --output_dir experiments/candiffsr_100k

python train_candiffsr.py --train_hr_dir /path/to/hr --output_dir experiments/candiffsr_100k \
  --resume experiments/candiffsr_100k/last.pt

python scripts/export_checkpoint.py --input experiments/candiffsr_100k/last.pt \
  --output preset/models/candiffsr.pt
```

## Citation

```bibtex
@misc{liu2026candiffsr,
  title  = {{CanDiffSR}: Canonical Observation-Anchored One-Step Diffusion for Remote Sensing Image Super-Resolution},
  author = {Liu, Yide and Liu, Qiaoyuan and Che, Hui and Chen, Zhouchang and Xiao, Chongzhuo and Sun, Haijiang},
  year   = {2026},
  url    = {https://github.com/LED-666/CanDiffSR}
}
```

## License

[MIT License](LICENSE). See the [third-party notices](THIRD_PARTY.md) for upstream components.
