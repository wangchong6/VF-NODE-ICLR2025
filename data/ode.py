"""Simple PyTorch-based ODE definitions used for data generation."""
from __future__ import annotations

from dataclasses import dataclass
from typing import Tuple

import torch
from torchdiffeq import odeint


@dataclass
class DataODE:
    args: Tuple[float, ...]
    y0_range: Tuple[Tuple[float, float], ...]

    def __call__(self, t: torch.Tensor, y: torch.Tensor, args):
        raise NotImplementedError

    def simulate(
        self,
        generator: torch.Generator,
        T: float,
        point_num: int = 100,
        traj_num: int = 25,
    ):
        y0_range_tensor = torch.tensor(self.y0_range, dtype=torch.float64)
        y0_ratio = torch.rand((traj_num, y0_range_tensor.shape[0]), generator=generator)
        interval = y0_range_tensor[:, 1] - y0_range_tensor[:, 0]
        y0 = y0_ratio * interval + y0_range_tensor[:, 0]

        ts = torch.sort(
            torch.rand((traj_num, point_num), generator=generator) * T, dim=1
        ).values
        _, ys = self._solve(ts, y0)
        return ts, ys

    def simulate_ts(self, generator: torch.Generator, ts: torch.Tensor):
        traj_num = ts.shape[0]
        y0_range_tensor = torch.tensor(self.y0_range, dtype=torch.float64)
        y0_ratio = torch.rand((traj_num, y0_range_tensor.shape[0]), generator=generator)
        interval = y0_range_tensor[:, 1] - y0_range_tensor[:, 0]
        y0 = y0_ratio * interval + y0_range_tensor[:, 0]
        _, ys = self._solve(ts, y0)
        return ys

    def vector_field(self, ts: torch.Tensor, ys: torch.Tensor):
        return torch.stack([self(t, y, self.args) for t, y in zip(ts, ys)])

    def _solve(self, ts: torch.Tensor, y0: torch.Tensor):
        def solve_single(single_ts, single_y0):
            sol = odeint(
                lambda _t, y: self(_t, y, self.args),
                single_y0,
                single_ts,
                method="dopri5",
                rtol=1e-3,
                atol=1e-6,
            )
            return sol

        ys = torch.stack([solve_single(t, y) for t, y in zip(ts, y0)])
        return ts, ys


class Gompertz(DataODE):
    args: Tuple[float, ...] = (1.5, 1.5)
    y0_range: Tuple[Tuple[float, float], ...] = ((0.1, 1.1),)

    def __init__(self):
        super().__init__(self.args, self.y0_range)

    def __call__(self, t: torch.Tensor, y: torch.Tensor, args):
        th1, th2 = args
        return -th1 * y * torch.log(th2 * y)
