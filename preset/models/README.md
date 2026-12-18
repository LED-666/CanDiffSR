# Pretrained models

Download or symlink these assets. The paths are relative to this directory.

| Asset | Download | Path |
|---|---|---|
| **Stable Diffusion 2.1-base** (`unet/` and `vae/` only) | [Hugging Face](https://huggingface.co/stabilityai/stable-diffusion-2-1-base) / [ModelScope](https://modelscope.cn/models/AI-ModelScope/stable-diffusion-2-1-base) | `stable-diffusion-2-1-base/` |
| **DINOv3 ConvNeXt-Large** | [GitHub](https://github.com/facebookresearch/dinov3) / [Hugging Face](https://huggingface.co/facebook/dinov3-convnext-large-pretrain-lvd1689m) | `dinov3_convnext_large_pretrain_lvd1689m-61fa432d.pth` |
| **CanDiffSR Pretrained Weights** (`candiffsr.pt`, ~44 MB) | [Baidu Netdisk](https://pan.baidu.com/s/1Lp_Mdq4SwWpmZArj689alA?pwd=k6bc) (code: `k6bc`) | `candiffsr.pt` |

SHA-256 for `candiffsr.pt`: `9341c4c242b0ab7026ffb8a11a5383ea16ba270dce66089fe03e8f12fdf3e74e`.

Each SD 2.1-base subfolder needs `config.json` and its Diffusers model weights. Use Meta's native PyTorch `.pth` file for DINOv3.
