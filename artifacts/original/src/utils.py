# src/utils.py
from __future__ import annotations
import random
import numpy as np
import torch
import matplotlib.pyplot as plt
from dataclasses import dataclass

def set_seed(seed: int):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)

@dataclass
class LinearEpsilon:
    start: float
    end: float
    decay_steps: int
    def value(self, step: int):
        if step >= self.decay_steps:
            return self.end
        t = step / max(1, self.decay_steps)
        return self.start + t * (self.end - self.start)

def plot_curves(logs, dirpath: str = "plots"):
    import os
    os.makedirs(dirpath, exist_ok=True)

    if logs.losses:
        plt.figure()
        plt.plot(logs.steps, logs.losses)
        plt.xlabel("Env steps"); plt.ylabel("DQN Loss (MSE)")
        plt.title("Training Loss vs Steps")
        plt.savefig(f"{dirpath}/loss_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

    if logs.eval_returns:
        plt.figure()
        plt.plot(logs.eval_steps, logs.eval_returns)
        plt.xlabel("Env steps"); plt.ylabel("Average Return (eval)")
        plt.title("Evaluation Return vs Steps")
        plt.savefig(f"{dirpath}/return_curve.png", dpi=150, bbox_inches="tight")
        plt.close()

def plot_multi_returns(curves, out_path: str):
    plt.figure()
    for c in curves:
        plt.plot(c['steps'], c['returns'], label=c.get('label','run'))
    plt.xlabel("Env steps"); plt.ylabel("Average Return (eval)")
    plt.title("Evaluation Return vs Steps (Ablations)")
    plt.legend()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()

def plot_multi_losses(curves, out_path: str):
    plt.figure()
    for c in curves:
        plt.plot(c['steps'], c['losses'], label=c.get('label','run'))
    plt.xlabel("Env steps"); plt.ylabel("DQN Loss (MSE)")
    plt.title("Training Loss vs Steps (Ablations)")
    plt.legend()
    plt.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close()
