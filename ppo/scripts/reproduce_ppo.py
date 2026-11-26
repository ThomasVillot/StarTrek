"""
reproduce_ppo.py
Script de reproduction one-click pour l'agent PPO.
Lance l'ensemble des expériences et régénère tous les plots et CSV.

Usage:
    python scripts/reproduce_ppo.py
    python scripts/reproduce_ppo.py --skip-train
    python scripts/reproduce_ppo.py --seeds 0 1 2
    python scripts/reproduce_ppo.py --fast

Ordre d'exécution :
    1. Train seeds 0-4 avec ppo_default.yaml
    2. Eval multi-seed -> results/eval_ppo_results.csv
    3. Re-entraîne les seeds mal convergées (mean < -200)
    4. Plot mean +/- 95% CI par seed
    5. Courbe d'apprentissage avec bande CI sur les 5 seeds
    6. Summary CSV global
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

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

SEEDS = list(range(5))
PPO_CFG = "ppo/configs/ppo_default.yaml"
RESULTS_DIR = Path("results/ppo")
CKPT_DIR = Path("results/ppo/checkpoints")
CONVERGENCE_THRESHOLD = -200.0
ROLLING_WINDOW = 50
TARGET_SCORE = 200
Z_95 = 1.96


def run_cmd(cmd: list[str], desc: str = "") -> int:
    label = desc or " ".join(cmd[:3])
    print(f"\n{'='*60}\n[repro_ppo] {label}\n{'='*60}")
    ret = subprocess.run(cmd, check=False)
    if ret.returncode != 0:
        print(f"[repro_ppo] AVERTISSEMENT : commande terminee avec code {ret.returncode}")
    return ret.returncode


def step_train(seeds: list[int], cfg_path: str) -> None:
    for seed in seeds:
        run_cmd(
            [sys.executable, "ppo/train.py", "--config", cfg_path, "--seed", str(seed)],
            f"Training PPO seed={seed}",
        )


def step_eval(seeds: list[int], cfg_path: str) -> dict:
    run_cmd(
        [
            sys.executable, "ppo/eval.py",
            "--multi-seed",
            "--config", cfg_path,
            "--episodes", "100",
            "--out-csv", str(RESULTS_DIR / "eval_ppo_results.csv"),
        ],
        "Evaluation PPO multi-seed (100 ep x 5 seeds)",
    )

    csv_path = RESULTS_DIR / "eval_ppo_results.csv"
    if not csv_path.exists():
        return {}
    with open(csv_path) as f:
        return {row["seed"]: row for row in csv.DictReader(f)}


def plot_ci(eval_rows: dict, out_dir: Path) -> None:
    """Bar chart mean +/- 95% CI par seed."""
    seed_rows = {k: v for k, v in eval_rows.items() if k != "ALL"}
    if not seed_rows:
        return

    seeds = sorted(seed_rows.keys(), key=lambda x: int(x))
    means = [float(seed_rows[s]["mean"]) for s in seeds]
    ci95s = [float(seed_rows[s]["ci95"]) for s in seeds]

    fig, ax = plt.subplots(figsize=(8, 4))
    xs = range(len(seeds))
    ax.bar(xs, means, yerr=ci95s, capsize=5,
           color="#E05C2A", edgecolor="white", error_kw={"ecolor": "#5B9BD5", "lw": 2})
    ax.axhline(TARGET_SCORE, color="#2CA02C", linestyle="--", linewidth=1.5,
               label=f"Objectif ({TARGET_SCORE})")

    if "ALL" in eval_rows:
        agg_mean = float(eval_rows["ALL"]["mean"])
        agg_ci95 = float(eval_rows["ALL"]["ci95"])
        ax.axhline(agg_mean, color="#9467BD", linestyle="-", linewidth=1.5,
                   label=f"Moyenne seeds={agg_mean:.1f} +/- {agg_ci95:.1f}")

    ax.set_xticks(list(xs))
    ax.set_xticklabels([f"Seed {s}" for s in seeds])
    ax.set_ylabel("Mean return (100 ep)")
    ax.set_title("PPO LunarLander — Performance par seed (mean +/- 95% CI)")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "eval_ppo_ci_per_seed.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[repro_ppo] Plot CI -> {out_path}")


def plot_learning_curves_ci(seeds: list[int], out_dir: Path) -> None:
    """Courbe d'apprentissage avec bande CI 95% sur une fenêtre glissante."""
    all_returns: list[list[float]] = []
    min_ep = float("inf")

    for seed in seeds:
        csv_path = RESULTS_DIR / f"ppo_seed{seed}_metrics.csv"
        if not csv_path.exists():
            continue
        with open(csv_path) as f:
            rets = [float(row["return"]) for row in csv.DictReader(f)]
        all_returns.append(rets)
        min_ep = min(min_ep, len(rets))

    if not all_returns or min_ep == float("inf"):
        print("[repro_ppo] Pas de CSV de training trouves pour le plot CI courbes.")
        return

    min_ep = int(min_ep)
    arr = np.array([r[:min_ep] for r in all_returns])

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
    ax.axhline(TARGET_SCORE, color="#2CA02C", linestyle="--", linewidth=1.5,
               label=f"Objectif ({TARGET_SCORE})")
    ax.set_xlabel("Episode")
    ax.set_ylabel(f"Return (moyenne glissante {window} ep)")
    ax.set_title("PPO LunarLander — Courbe d'apprentissage (mean +/- 95% CI sur 5 seeds)")
    ax.legend(fontsize=9)
    ax.grid(True, alpha=0.3)
    fig.tight_layout()

    out_path = out_dir / "ppo_learning_curve_ci.png"
    fig.savefig(out_path, dpi=150)
    plt.close(fig)
    print(f"[repro_ppo] Learning curve CI -> {out_path}")


def write_summary_csv(eval_rows: dict, out_dir: Path) -> None:
    out_path = out_dir / "ppo_summary.csv"
    fieldnames = ["seed", "mean", "std", "ci95", "min", "max"]
    with open(out_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for seed, row in sorted(eval_rows.items(), key=lambda x: str(x[0])):
            writer.writerow({k: row.get(k, "") for k in fieldnames})
    print(f"[repro_ppo] Summary CSV -> {out_path}")


def parse_args():
    p = argparse.ArgumentParser(description="One-click repro PPO LunarLander")
    p.add_argument("--seeds", type=int, nargs="+", default=SEEDS)
    p.add_argument("--config", type=str, default=PPO_CFG)
    p.add_argument("--skip-train", action="store_true",
                   help="Saute le training (checkpoints deja presents)")
    p.add_argument("--fast", action="store_true",
                   help="Limite les episodes pour un test rapide")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()
    RESULTS_DIR.mkdir(parents=True, exist_ok=True)
    CKPT_DIR.mkdir(parents=True, exist_ok=True)

    if not args.skip_train:
        step_train(seeds=args.seeds, cfg_path=args.config)

    eval_rows = step_eval(seeds=args.seeds, cfg_path=args.config)

    failed_seeds = [
        int(s) for s, row in eval_rows.items()
        if s != "ALL" and float(row["mean"]) < CONVERGENCE_THRESHOLD
    ]
    if failed_seeds:
        print(f"\n[repro_ppo] Seeds mal converges (mean < {CONVERGENCE_THRESHOLD}): {failed_seeds}")
        step_train(seeds=failed_seeds, cfg_path=args.config)
        eval_rows = step_eval(seeds=args.seeds, cfg_path=args.config)

    plot_ci(eval_rows, RESULTS_DIR)
    plot_learning_curves_ci(args.seeds, RESULTS_DIR)

    if eval_rows:
        write_summary_csv(eval_rows, RESULTS_DIR)

    print("\n[repro_ppo] Termine. Tous les assets sont dans ./results/")
