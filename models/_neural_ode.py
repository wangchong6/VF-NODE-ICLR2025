"""PyTorch implementation of a Neural ODE used for time–series regression."""
from typing import Callable

import torch
from torch import nn
from torchdiffeq import odeint


class ODEFunc(nn.Module):
    def __init__(
        self,
        obs_size: int,
        width_size: int = 64,
        depth: int = 4,
        activation: Callable[[torch.Tensor], torch.Tensor] = torch.nn.functional.elu,
        final_activation: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
    ) -> None:
        super().__init__()
        layers = []
        in_features = obs_size
        for _ in range(depth - 1):
            layers.append(nn.Linear(in_features, width_size))
            layers.append(nn.ReLU() if activation is None else nn.Identity())
            in_features = width_size
        layers.append(nn.Linear(in_features, obs_size))
        self.hidden = nn.Sequential(*layers)
        self.activation = activation
        self.final_activation = final_activation

    def forward(self, t: torch.Tensor, y: torch.Tensor) -> torch.Tensor:
        out = y
        for idx, layer in enumerate(self.hidden):
            out = layer(out)
            is_last = idx == len(self.hidden) - 1
            if isinstance(layer, nn.Linear) and not is_last:
                out = self.activation(out)
        out = self.final_activation(out)
        return out


class NeuralODE(nn.Module):
    def __init__(
        self,
        obs_size: int,
        width_size: int = 64,
        depth: int = 4,
        activation: Callable[[torch.Tensor], torch.Tensor] = torch.nn.functional.elu,
        final_activation: Callable[[torch.Tensor], torch.Tensor] = lambda x: x,
        solver: str = "dopri5",
        rtol: float = 1e-3,
        atol: float = 1e-6,
    ) -> None:
        super().__init__()
        self.ode_func = ODEFunc(obs_size, width_size, depth, activation, final_activation)
        self.solver = solver
        self.rtol = rtol
        self.atol = atol

    def forward(
        self,
        ts: torch.Tensor,
        y0: torch.Tensor,
        *,
        return_full: bool = True,
    ) -> torch.Tensor:
        if ts.dim() == 1:
            sol = odeint(
                self.ode_func,
                y0,
                ts,
                method=self.solver,
                rtol=self.rtol,
                atol=self.atol,
            )
            return sol if return_full else sol[-1]

        preds = []
        for single_ts, single_y0 in zip(ts, y0):
            preds.append(self(single_ts, single_y0, return_full=True))
        return torch.stack(preds)

    def vector_field(self, ts: torch.Tensor, ys: torch.Tensor) -> torch.Tensor:
        outputs = []
        for single_t, single_y in zip(ts, ys):
            outputs.append(self.ode_func(single_t, single_y))
        return torch.stack(outputs)
