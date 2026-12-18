"""Online Real-ESRGAN degradation dataset yielding aligned (LQ, CLR, HR) triplets."""

from __future__ import annotations

import os
import random
from contextlib import contextmanager, nullcontext
from pathlib import Path

import numpy as np
import torch
import torchvision.transforms.functional as TF
from PIL import Image
from torchvision import transforms

from candiffsr.data.realesrgan import RealESRGAN_degradation


@contextmanager
def temporary_random_seed(seed: int):
    py_state = random.getstate()
    np_state = np.random.get_state()
    th_state = torch.random.get_rng_state()
    random.seed(int(seed))
    np.random.seed(int(seed) % (2**32))
    torch.manual_seed(int(seed))
    try:
        yield
    finally:
        random.setstate(py_state)
        np.random.set_state(np_state)
        torch.random.set_rng_state(th_state)


def deterministic_sample_index(position: int, dataset_size: int, seed: int) -> int:
    mask = (1 << 64) - 1
    value = (int(position) + int(seed) + 0x9E3779B97F4A7C15) & mask
    value = ((value ^ (value >> 30)) * 0xBF58476D1CE4E5B9) & mask
    value = ((value ^ (value >> 27)) * 0x94D049BB133111EB) & mask
    value ^= value >> 31
    return value % dataset_size


class DeterministicReplacementSampler(torch.utils.data.Sampler):
    """Step-addressable sampler supporting exact training resumption."""

    def __init__(self, dataset_size: int, start_position: int, num_samples: int, seed: int):
        self.dataset_size = int(dataset_size)
        self.start_position = int(start_position)
        self.num_samples = int(num_samples)
        self.seed = int(seed)

    def __iter__(self):
        for pos in range(self.start_position, self.start_position + self.num_samples):
            yield (deterministic_sample_index(pos, self.dataset_size, self.seed), pos)

    def __len__(self) -> int:
        return self.num_samples


def _worker_init(_worker_id: int):
    torch.set_num_threads(1)
    try:
        import cv2

        cv2.setNumThreads(0)
    except ImportError:
        pass


def build_train_dataloader_kwargs(cfg) -> dict:
    workers = int(cfg.dataloader_num_workers)
    opts = {
        "num_workers": workers,
        "pin_memory": bool(cfg.dataloader_pin_memory),
    }
    if workers > 0:
        opts.update(
            prefetch_factor=int(cfg.dataloader_prefetch_factor),
            persistent_workers=bool(cfg.dataloader_persistent_workers),
            worker_init_fn=_worker_init,
        )
    return opts


class OnlineSRDataset(torch.utils.data.Dataset):
    """Load HR images and synthesize paired degraded LQ and bandwidth-matched CLR on the fly."""

    def __init__(
        self,
        list_path: str,
        deg_file_path: str,
        *,
        train_hr_dir: str | None = None,
        resolution: int = 512,
        scale: int = 4,
        deterministic_degradation_seed: int = 20260818,
    ):
        super().__init__()
        self.degradation = RealESRGAN_degradation(deg_file_path, device="cpu")
        self.scale = int(scale)
        self.deterministic_seed = int(deterministic_degradation_seed)
        self.crop_preproc = transforms.Compose(
            [
                transforms.RandomCrop((resolution, resolution)),
                transforms.Resize((resolution, resolution)),
                transforms.RandomHorizontalFlip(),
            ]
        )

        root = None if train_hr_dir is None else Path(train_hr_dir)
        with open(list_path, "r", encoding="utf-8") as handle:
            entries = [line.strip() for line in handle if line.strip()]
        if not entries:
            raise ValueError(f"Training image list is empty: {list_path}")

        self.gt_list = []
        for entry in entries:
            p = Path(entry)
            if not p.is_absolute():
                if root is None:
                    raise ValueError(
                        f"Relative path {entry!r} in {list_path} requires --train_hr_dir."
                    )
                p = root / p
            self.gt_list.append(str(p))

    def __len__(self) -> int:
        return len(self.gt_list)

    def __getitem__(self, idx):
        if isinstance(idx, (tuple, list)) and len(idx) == 2:
            original_index, sample_position = int(idx[0]), int(idx[1])
        else:
            original_index = sample_position = int(idx)

        ctx = (
            temporary_random_seed(self.deterministic_seed + sample_position)
            if self.deterministic_seed >= 0
            else nullcontext()
        )
        with ctx:
            gt_path = self.gt_list[original_index]
            if not os.path.isfile(gt_path):
                raise FileNotFoundError(f"Training HR image not found: {gt_path}")
            gt_img = self.crop_preproc(Image.open(gt_path).convert("RGB"))
            hr_t, lq_t, clr_t = self.degradation.degrade_process(
                np.asarray(gt_img) / 255.0,
                resize_bak=True,
                return_clean_lr=True,
                clean_lr_scale=self.scale,
            )
            hr_t = TF.normalize(hr_t.squeeze(0), mean=[0.5], std=[0.5])
            lq_t = TF.normalize(lq_t.squeeze(0), mean=[0.5], std=[0.5])
            clr_t = TF.normalize(clr_t.squeeze(0), mean=[0.5], std=[0.5])

        return {
            "hr": hr_t,
            "lq": lq_t,
            "clr": clr_t,
        }
