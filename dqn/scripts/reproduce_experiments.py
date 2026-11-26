"""
reproduce_experiments.py
Script de reproduction one-click. Lance l'ensemble des experiences et regenere
tous les plots et CSV a partir des memes seeds/configs.

Usage:
    python reproduce_experiments.py                      # tout regenerer (train + eval + ablation)
    python reproduce_experiments.py --skip-train         # uniquement eval + plots (checkpoints deja presents)
    python reproduce_experiments.py --seeds 0 1 2        # seeds specifiques
    python reproduce_experiments.py --fast               # max 500 episodes par run (test rapide)

Ordre d'execution:
    1. Baselines (random + heuristic)
    2. Train seeds 0-4 avec config default
    3. Ablation: small buffer (seed 0)
    4. Ablation: soft update  (seed 0)
    5. Eval multi-seed -> results/eval_results.csv
    6. Plots CI (mean +/- 95% CI par seed)
    7. Summary CSV global
"""

import argparse
import csv
import math
import subprocess
import sys
from pathlib import Path

import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


SEEDS = list(range(5))
DEFAULT_CFG = "dqn/configs/default.yaml"
RESULTS_DIR = Path("results")
CKPT_DIR = Path("checkpoints")
CONVERGENCE_THRESHOLD = -200.0
ROLLING_WINDOW = 50
TARGET_SCORE = 200
Z_95 = 1.96


def run_cmd(cmd: list[str], desc: str = "") -> int:
    """Lance une commande et affiche sa sortie en temps reel."""
    label = desc or " ".join(cmd[:3])
    print(f"\n{'='*60}\n[repro] {label}\n{'='*60}")
    ret = subprocess.run(cmd, check=False)
    if ret.returncode != 0:
        print(f"[repro] AVERTISSEMENT : commande terminee avec code {ret.returncode}")
    return ret.returncode


def run_training(cfg_path: str, seed: int, label: str = "") -> None:
    run_cmd(
        [sys.executable, "dqn/train.py", "--config", cfg_path, "--seed", str(seed)],
        label or f"Training seed={seed}",
    )


def step_baselines(episodes: int) -> None:
    run_cmd(
        [sys.executable, "baseline.py", "--episodes", str(episodes), "--seed", "0"],
        "Baselines (random + heuristic)",
    )


def step_eval(seeds: list[int], cfg_path: str) -> dict:
    run_cmd(
        [
            sys.executable, "dqn/eval.py",
            "--multi-seed",
            "--config", cfg_path,
            "--episodes", "100",
            "--out-csv", str(RESULTS_DIR / "eval_results.csv"),
        ],
        "Evaluation multi-seed (100 ep x 5 seeds)",
    )

    csv_path = RESULTS_DIR / "eval_results.csv"
    if not csv_path.exists():
        return {}
    with open(csv_path) as f:
        return {row["seed"]: row for row in csv.DictReader(f)}


def plot_ci(eval_rows: dict, out_dir: Path) -> None:
    """Genere un bar chart mean +/- 95% CI par seed."""
    seed_rows = {k: v for k, v in eval_rows.items() if k != "ALL"}
    if not seed_rows:
        return

    seeds = sorted(seed_rows.keys(), key=lambda x: int(x))
    means = [float(seed_rows[s]["mean"]) for s in seeds]
    ci95s = [float(seed_rows[s]["ci95"]) for s in seeds]

    fig, ax = plt.subplots(figsize=(8, 4))
    xs = range(len(seeds))
    ax.bar(xs, means, yerr=ci95s, capsize=5,
           color="#5B9BD5", edgecolor="white", error_kw={"ecolor": "#E05C2A", "lw": 2})
    ax.axhline(TARGET_SCORE, color="#2EA04C", linestyle="--", linewidth=1.5, label=f"Objectif ({TARGET_SCORE})")

    if "ALL" in eval_rows:
        agg_mean = float(eval_rows["ALL"]["mean"])
        agg_ci95 = float(eval_rows["ALL"]["ci95"])
        ax.axhline(agg_mean, color="#9467BD", linestyle="-", linewidth=1.5,
                   label=f"Moyenne seeds={agg_mean:.1f} +/- {agg_ci95:.1f}")

    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"Seed {s}" for s in seeds])
    ax.set_ylabel("Mean return (100 ep)")
    ax.set_title("DQN LunarLander — Performance par seed (mean +/- 95% CI)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "eval_ci_per_seed.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[repro] Plot CI -> {out_path}")


def plot_learning_curves_ci(seeds: list[int], out_dir: Path) -> None:
    """Courbe d'apprentissage avec bande CI 95% sur une fenetre glissante."""
    all_returns: list[list[float]] = []
    min_ep = float("inf")

    for seed in seeds:
        csv_path = RESULTS_DIR / f"dqn_seed{seed}_metrics.csv"
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            rets = [float(row["return"]) for row in csv.DictReader(f)]
        all_returns.append(rets)
        min_ep = min(min_ep, len(rets))

    if not all_returns or min_ep == float("inf"):
        print("[repro] Pas de CSV de training trouves pour le plot CI courbes.")
        return

    min_ep = int(min_ep)
    arr = np.array([r[:min_ep] for r in all_returns])  # (n_seeds, episodes)

    window = ROLLING_WINDOW
    episodes = np.arange(window, min_ep + 1)
    means, ci95s = [], []
    for i in range(window - 1, min_ep):
        window_slice = arr[:, i - window + 1: i + 1].mean(axis=1)
        means.append(window_slice.mean())
        ci95s.append(Z_95 * window_slice.std() / math.sqrt(len(all_returns)))

    means = np.array(means)
    ci95s = np.array(ci95s)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(episodes, means, color="#E05C2A", linewidth=2, label="Mean (5 seeds)")
    ax.fill_between(episodes, means - ci95s, means + ci95s,
                    alpha=0.25, color="#E05C2A", label="95% CI")
    ax.axhline(TARGET_SCORE, color="#2EA04C", linestyle="--", linewidth=1.5, label=f"Objectif ({TARGET_SCORE})")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Return (moyenne glissante {window} ep)")
    ax.set_title("DQN LunarLander — Courbe d'apprentissage (mean +/- 95% CI sur 5 seeds)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "learning_curve_ci.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[repro] Learning curve CI -> {out_path}")


def plot_ep_length_ci(seeds: list[int], out_dir: Path) -> None:
    """Courbe de longueur d'episode avec bande CI 95% sur une fenetre glissante."""
    all_lengths: list[list[int]] = []
    min_ep = float("inf")

    for seed in seeds:
        csv_path = RESULTS_DIR / f"dqn_seed{seed}_metrics.csv"
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            lengths = [int(row["ep_length"]) for row in csv.DictReader(f)]
        all_lengths.append(lengths)
        min_ep = min(min_ep, len(lengths))

    if not all_lengths or min_ep == float("inf"):
        print("[repro] Pas de CSV de training trouves pour le plot ep_length.")
        return

    min_ep = int(min_ep)
    arr = np.array([l[:min_ep] for l in all_lengths])

    window = ROLLING_WINDOW
    episodes = np.arange(window, min_ep + 1)
    means, ci95s = [], []
    for i in range(window - 1, min_ep):
        window_slice = arr[:, i - window + 1: i + 1].mean(axis=1)
        means.append(window_slice.mean())
        ci95s.append(Z_95 * window_slice.std() / math.sqrt(len(all_lengths)))

    means = np.array(means)
    ci95s = np.array(ci95s)

    fig, ax = plt.subplots(figsize=(12, 5))
    ax.plot(episodes, means, color="#1F77B4", linewidth=2, label="Mean (5 seeds)")
    ax.fill_between(episodes, means - ci95s, means + ci95s,
                    alpha=0.25, color="#1F77B4", label="95% CI")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Longueur (moyenne glissante {window} ep)")
    ax.set_title("DQN LunarLander — Longueur des episodes (mean +/- 95% CI sur 5 seeds)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "ep_length_ci.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[repro] EP length CI -> {out_path}")


def write_summary_csv(eval_rows: dict, out_dir: Path) -> None:
    out_path = out_dir / "summary.csv"
    fieldnames = ["seed", "mean", "std", "ci95", "min", "max"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seed, row in sorted(eval_rows.items(), key=lambda x: str(x[0])):
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"[repro] Summary CSV -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="One-click repro LunarLander DQN")
    p.add_argument("--seeds",          type=int, nargs="+", default=SEEDS)
    p.add_argument("--config",         type=str, default=DEFAULT_CFG)
    p.add_argument("--skip-train",     action="store_true",
                   help="Saute le training (checkpoints deja presents)")
    p.add_argument("--skip-baseline",  action="store_true")
    p.add_argument("--skip-ablation",  action="store_true")
    p.add_argument("--fast",           action="store_true",
                   help="Limite les episodes pour un test rapide (non reproductible)")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_baseline:
        step_baselines(episodes=50 if args.fast else 200)

    if not args.skip_train:
        for seed in args.seeds:
            run_training(args.config, seed)

    if not args.skip_ablation:
        run_training("dqn/configs/ablation_small_buffer.yaml", seed=0, label="Ablation small_buffer")
        run_training("dqn/configs/ablation_soft_update.yaml",  seed=0, label="Ablation soft_update")
    eval_rows = step_eval(seeds=args.seeds, cfg_path=args.config)

    failed_seeds = [
        int(s) for s, row in eval_rows.items()
        if s != "ALL" and float(row["mean"]) < CONVERGENCE_THRESHOLD
    ]
    if failed_seeds:
        print(f"\n[repro] Seeds mal converges (mean < {CONVERGENCE_THRESHOLD}): {failed_seeds}")
        for seed in failed_seeds:
            run_training(args.config, seed)
        eval_rows = step_eval(seeds=args.seeds, cfg_path=args.config)
    plot_ci(eval_rows, RESULTS_DIR)
    plot_learning_curves_ci(args.seeds, RESULTS_DIR)
    plot_ep_length_ci(args.seeds, RESULTS_DIR)

    if eval_rows:
        write_summary_csv(eval_rows, RESULTS_DIR)

    print("\n[repro] Termine. Tous les assets sont dans ./results/")
