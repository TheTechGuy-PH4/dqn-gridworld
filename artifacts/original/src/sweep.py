from __future__ import annotations
import argparse
from typing import Dict, Any

from .config import Config
from .gridworld import Gridworld3x4, GridSpec
from .trainer import Trainer
from .agent import DQNAgent
from .utils import plot_multi_returns, plot_multi_losses

def build_env(cfg: Config):
    spec = GridSpec(
        rows=cfg.rows, cols=cfg.cols, step_cost=cfg.step_cost,
        terminal_pos_rew=cfg.terminal_pos_rew,
        terminal_pos_pen=cfg.terminal_pos_pen,
        wall_pos=cfg.wall_pos,
        slip_probs=cfg.slip_probs,
        start_pos=cfg.start_pos,
    )
    return Gridworld3x4(spec)

def run_one(run_name: str, overrides: Dict[str, Any]):
    cfg = Config()
    for k, v in overrides.items():
        if not hasattr(cfg, k):
            raise ValueError(f"Unknown Config field: {k}")
        setattr(cfg, k, v)

    env = build_env(cfg)
    def make_agent():
        return DQNAgent(
            obs_dim=env.n_states,
            n_actions=env.n_actions,
            hidden_sizes=cfg.hidden_sizes,
            lr=cfg.lr,
            gamma=cfg.gamma,
        )
    trainer = Trainer(env, cfg, make_agent)
    trainer.run()
    return {
        'name': run_name,
        'loss_steps': list(trainer.logs.steps),
        'loss_values': list(trainer.logs.losses),
        'eval_steps': list(trainer.logs.eval_steps),
        'eval_returns': list(trainer.logs.eval_returns),
        'overrides': overrides
    }

def parse_pair(s: str):
    if "=" not in s:
        raise argparse.ArgumentTypeError("Use key=value syntax.")
    k, v = s.split("=", 1)
    v = v.strip()
    if v.startswith("(") and v.endswith(")"):
        v_eval = eval(v, {})
    else:
        try:
            v_eval = int(v)
        except ValueError:
            try:
                v_eval = float(v)
            except ValueError:
                if v.lower() in {"true","false"}:
                    v_eval = (v.lower() == "true")
                else:
                    v_eval = v
    return k, v_eval

def main():
    parser = argparse.ArgumentParser(description="Run ablation sweeps and plot combined curves.")
    parser.add_argument("--name", default="ablations")
    parser.add_argument("--variant", action="append", nargs="+", metavar=("key=value"),
                        help="One variant (repeat --variant for multiple).")
    parser.add_argument("--plotdir", default="plots")
    args = parser.parse_args()

    if not args.variant:
        print("No variants provided. Example:\n  python -m src.sweep --name lr --variant lr=0.0003 --variant lr=0.001 --variant lr=0.003")
        return

    results = []
    for i, var_list in enumerate(args.variant):
        overrides = dict(parse_pair(s) for s in var_list)
        label_parts = [f"{k}={overrides[k]}" for k in sorted(overrides.keys())]
        label = ", ".join(label_parts) or f"run{i+1}"
        print(f"\n=== Running variant {i+1}: {label} ===")
        res = run_one(label, overrides)
        results.append(res)

    ret_curves = [ {'steps': r['eval_steps'], 'returns': r['eval_returns'], 'label': r['name']} for r in results ]
    loss_curves = [ {'steps': r['loss_steps'], 'losses': r['loss_values'], 'label': r['name']} for r in results ]

    import os
    os.makedirs(args.plotdir, exist_ok=True)
    ret_path = f"{args.plotdir}/return_curve_{args.name}.png"
    loss_path = f"{args.plotdir}/loss_curve_{args.name}.png"
    plot_multi_returns(ret_curves, ret_path)
    plot_multi_losses(loss_curves, loss_path)
    print(f"Saved: {ret_path}\nSaved: {loss_path}")

if __name__ == "__main__":
    main()
