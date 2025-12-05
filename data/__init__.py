"""PyTorch data utilities for training and evaluation."""
from __future__ import annotations

from typing import Tuple

import torch
from omegaconf import DictConfig

from .ode import Gompertz, DataODE


def generate_single_set(ts: torch.Tensor, ys: torch.Tensor, noise_level: float, ratio: float):
    noise = noise_level * ys.std(dim=1, keepdim=True) * torch.randn_like(ys)
    noisy = ys + noise
    mask = (torch.rand_like(noisy) < ratio).to(noisy.dtype)
    return ts, noisy * mask


def load_ode_data(generator: torch.Generator, cfg: DictConfig):
    val_size = cfg.data.traj_num // 6
    train_size = cfg.data.traj_num - 2 * val_size

    dynamic: DataODE = Gompertz()
    raw_ts, raw_ys = dynamic.simulate(
        generator, cfg.data.T, cfg.data.point_num, cfg.data.traj_num
    )

    tr_ys, vl_ys, te_ys = raw_ys[:train_size], raw_ys[train_size:-val_size], raw_ys[-val_size:]
    tr_ts, vl_ts, te_ts = raw_ts[:train_size], raw_ts[train_size:-val_size], raw_ts[-val_size:]

    tr_set = generate_single_set(tr_ts, tr_ys, cfg.data.noise_level, cfg.data.ratio)
    vl_set = generate_single_set(vl_ts, vl_ys, cfg.data.noise_level, cfg.data.ratio)
    te_set = (te_ts, te_ys)
    return tr_set, vl_set, te_set


def generate_datasets(seed: int, cfg: DictConfig):
    generator = torch.Generator().manual_seed(seed)
    return load_ode_data(generator, cfg)


def generate_eval_datasets(seed: int, cfg: DictConfig):
    generator = torch.Generator().manual_seed(seed)
    dynamic: DataODE = Gompertz()
    batch_ts = torch.sort(
        torch.rand((cfg.data.traj_num, cfg.data.point_num), generator=generator) * cfg.data.T,
        dim=1,
    ).values
    batch_ys = dynamic.simulate_ts(generator, batch_ts)
    noise = cfg.data.noise_level * batch_ys.std(dim=1, keepdim=True) * torch.randn_like(batch_ys)
    sampled_bys = batch_ys + noise
    mask = (
        torch.rand(sampled_bys.shape, generator=generator, device=sampled_bys.device)
        < cfg.data.ratio
    ).to(sampled_bys.dtype)
    sampled_bys = sampled_bys * mask
    return batch_ts, batch_ys, sampled_bys
