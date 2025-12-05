"""PyTorch training loop for Neural ODE experiments."""
from __future__ import annotations

import logging
import os

import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from omegaconf import DictConfig, OmegaConf
import wandb

from models import NeuralODE
import data


log = logging.getLogger(__name__)


class Trainer:
    def __init__(self, cfg: DictConfig, output_dir: str) -> None:
        self.cfg = cfg
        self.output_dir = output_dir
        self.device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

        self.train_set, self.val_set, self.test_set = data.generate_datasets(cfg.seed, cfg)
        self.model = self.create_model().to(self.device)
        self.optimizer, self.scheduler = self.create_optimizer()
        self.criterion = nn.MSELoss()
        self.make_output_dirs()

        if cfg.use_wandb:
            wandb.init(
                project=f"VF-NODE-ICLR-{self.cfg.project}",
                name=f"{cfg.model}-{cfg.ode}-{cfg.loss}-{cfg.scheduler}-{cfg.data}-{cfg.opt_type}-seed{cfg.seed}",
                config=OmegaConf.to_container(cfg),
            )

    def create_model(self) -> NeuralODE:
        model_cfg = self.cfg.model
        return NeuralODE(
            obs_size=self.cfg.ode.obs_size,
            width_size=model_cfg.kwargs.width_size,
            depth=model_cfg.kwargs.depth,
            solver=model_cfg.solver.solver_type.lower(),
            rtol=model_cfg.solver.rtol,
            atol=model_cfg.solver.atol,
        )

    def create_optimizer(self):
        opt = torch.optim.Adam(self.model.parameters(), lr=self.cfg.scheduler.kwargs.peak_value)
        sched = torch.optim.lr_scheduler.CosineAnnealingLR(
            opt, T_max=self.cfg.scheduler.kwargs.transition_steps
        )
        return opt, sched

    def make_output_dirs(self):
        self.ckpt_dir = os.path.join(self.output_dir, "ckpt")
        self.fig_dir = os.path.join(self.output_dir, "figures")
        self.eval_dir = os.path.join(self.output_dir, "eval")
        for dir_ in [self.ckpt_dir, self.fig_dir, self.eval_dir]:
            os.makedirs(dir_, exist_ok=True)

    def _build_loader(self, ts: torch.Tensor, ys: torch.Tensor) -> DataLoader:
        dataset = TensorDataset(ts, ys)
        return DataLoader(dataset, batch_size=self.cfg.data.split_num, shuffle=True)

    def fit(self):
        train_loader = self._build_loader(*self.train_set)
        val_loader = self._build_loader(*self.val_set)

        best_val = float("inf")
        for epoch in range(self.cfg.epochs):
            self.model.train()
            running_loss = 0.0
            for batch_ts, batch_ys in train_loader:
                batch_ts = batch_ts.to(self.device)
                batch_ys = batch_ys.to(self.device)
                self.optimizer.zero_grad()
                preds = self.model(batch_ts, batch_ys[:, 0, :])
                loss = self.criterion(preds, batch_ys)
                loss.backward()
                self.optimizer.step()
                running_loss += loss.item()

            self.scheduler.step()
            val_loss = self.evaluate_split(val_loader)
            avg_loss = running_loss / max(1, len(train_loader))

            log.info(
                "epoch: %d train loss: %.4e val loss: %.4e lr: %.3e",
                epoch + 1,
                avg_loss,
                val_loss,
                self.scheduler.get_last_lr()[0],
            )
            if self.cfg.use_wandb:
                wandb.log(
                    {
                        "epoch": epoch + 1,
                        "lr": self.scheduler.get_last_lr()[0],
                        "train loss": avg_loss,
                        "val_loss": val_loss,
                    }
                )
            if val_loss < best_val:
                best_val = val_loss
                torch.save(self.model.state_dict(), os.path.join(self.ckpt_dir, "best.pt"))

    def evaluate_split(self, loader: DataLoader) -> float:
        self.model.eval()
        total_loss = 0.0
        with torch.no_grad():
            for batch_ts, batch_ys in loader:
                batch_ts = batch_ts.to(self.device)
                batch_ys = batch_ys.to(self.device)
                preds = self.model(batch_ts, batch_ys[:, 0, :])
                loss = self.criterion(preds, batch_ys)
                total_loss += loss.item()
        return total_loss / max(1, len(loader))

    def load_model(self):
        ckpt_path = os.path.join(self.ckpt_dir, "best.pt")
        if os.path.exists(ckpt_path):
            self.model.load_state_dict(torch.load(ckpt_path, map_location=self.device))

    def evaluate(self):
        self.load_model()
        eval_ts, eval_bys, sampled_bys = data.generate_eval_datasets(self.cfg.seed, self.cfg)
        eval_ts = eval_ts.to(self.device)
        eval_bys = eval_bys.to(self.device)
        sampled_bys = sampled_bys.to(self.device)
        with torch.no_grad():
            preds_clean = self.model(eval_ts, eval_bys[:, 0, :])
            preds_noisy = self.model(eval_ts, sampled_bys[:, 0, :])
        mse_clean = torch.mean((preds_clean - eval_bys) ** 2).item()
        mse_noisy = torch.mean((preds_noisy - eval_bys) ** 2).item()
        log.info("clean MSE: %.4e noisy MSE: %.4e", mse_clean, mse_noisy)
        if self.cfg.use_wandb:
            wandb.log({"clean_mse": mse_clean, "noisy_mse": mse_noisy})
