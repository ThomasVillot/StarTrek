"""
hyperparameter_sweep_ppo.py  —  Random Search
Tire N configs aléatoirement dans un espace continu/discret et les évalue
en parallèle sur plusieurs seeds.

Avantage vs grid search : même budget, espace 2x plus large exploré, et
les paramètres peu importants ne "gaspillent" pas de slots (Bergstra & Bengio 2012).

Espace exploré :
  lr           — log-uniforme [1e-4, 1e-3]   (était fixé à 3 valeurs)
  entropy_coef — uniforme     [0.01, 0.15]
  gae_lambda   — uniforme     [0.85, 0.99]
  clip_eps     — uniforme     [0.1, 0.3]      (était fixé à 0.1)
  n_epochs     — choix        {4, 8, 12, 16}  (était fixé à 8)
  batch_size   — choix        {16, 32, 64}    (était fixé à 16)

Usage :
    python ppo/scripts/hyperparameter_sweep_ppo.py
    python ppo/scripts/hyperparameter_sweep_ppo.py --trials 30 --episodes 1000 --workers 4
    python ppo/scripts/hyperparameter_sweep_ppo.py --sampling-seed 7   # autre tirage reproductible
"""

import argparse
import copy
import csv
import os
import sys
from multiprocessing import Pool, cpu_count
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent.parent.parent))

from shared.utils.common import load_config
from ppo.train import train


# ---------------------------------------------------------------------------
# Espace de recherche
# ---------------------------------------------------------------------------
# Chaque entrée : (distribution, *params)
#   "log_uniform"  (lo, hi) — tirage log-uniforme, idéal pour les LR
#   "uniform"      (lo, hi) — tirage uniforme continu
#   "choice"       [...]    — tirage uniforme parmi valeurs discrètes
PARAM_SPACE = {
    "algo.lr": ("log_uniform", 1e-4,  1e-3),
    "algo.entropy_coef": ("uniform", 0.01,  0.15),
    "algo.gae_lambda": ("uniform", 0.85, 0.99),
    "algo.clip_eps": ("uniform", 0.1, 0.3),
    "algo.n_epochs": ("choice", [4, 8, 12, 16]),
    "algo.batch_size": ("choice", [16, 32, 64]),
}

N_TRIALS = 20
SEEDS = [0, 1]


# ---------------------------------------------------------------------------
# Sampling
# ---------------------------------------------------------------------------

def sample_params(space: dict, rng: np.random.Generator) -> dict:
    overrides = {}
    for key, spec in space.items():
        dist = spec[0]
        if dist == "log_uniform":
            lo, hi = spec[1], spec[2]
            overrides[key] = float(np.exp(rng.uniform(np.log(lo), np.log(hi))))
        elif dist == "uniform":
            overrides[key] = float(rng.uniform(spec[1], spec[2]))
        elif dist == "choice":
            overrides[key] = rng.choice(spec[1]).item()
    return overrides


def fmt_val(val) -> str:
    if isinstance(val, float):
        return f"{val:.4g}"
    return str(val)


# ---------------------------------------------------------------------------
# Construction des jobs
# ---------------------------------------------------------------------------

def apply_overrides(cfg: dict, overrides: dict) -> dict:
    cfg = copy.deepcopy(cfg)
    for key, value in overrides.items():
        section, param = key.split(".")
        cfg[section][param] = value
    return cfg


def build_jobs(base_cfg: dict, max_episodes: int, out_dir: str,
               n_trials: int, sampling_seed: int) -> list[tuple]:
    rng  = np.random.default_rng(sampling_seed)
    jobs = []

    for trial in range(n_trials):
        overrides = sample_params(PARAM_SPACE, rng)

        cfg = apply_overrides(base_cfg, overrides)
        cfg["train"]["max_episodes"] = max_episodes
        cfg["paths"]["log_dir"] = out_dir
        cfg["paths"]["checkpoint_dir"] = os.path.join(out_dir, "checkpoints")
        cfg["paths"]["video_dir"] = os.path.join(out_dir, "videos")
        cfg["train"]["video_interval"] = 0

        for seed in SEEDS:
            run_name = f"T{trial:02d}_s{seed}"
            jobs.append((cfg, seed, run_name, trial, overrides))

    return jobs


# ---------------------------------------------------------------------------
# Exécution d'un job (dans un worker)
# ---------------------------------------------------------------------------

def run_job(args: tuple) -> dict:
    cfg, seed, run_name, trial_id, overrides = args
    metrics = train(cfg, seed, run_name=run_name)
    return {
        "run_name": run_name,
        "seed": seed,
        "trial_id": trial_id,
        "overrides": overrides,
        "best_mean": metrics["best_mean"],
        "final_mean": metrics["final_mean100"],
        "solved_at": metrics["solved_at"],
        "total_ep": metrics["total_episodes"],
    }


# ---------------------------------------------------------------------------
# Agrégation et affichage
# ---------------------------------------------------------------------------

def aggregate(results: list[dict]) -> list[dict]:
    by_trial: dict[int, list] = {}
    for r in results:
        by_trial.setdefault(r["trial_id"], []).append(r)

    aggregated = []
    for trial_id, runs in by_trial.items():
        best_means  = [r["best_mean"]  for r in runs]
        final_means = [r["final_mean"] for r in runs]
        aggregated.append({
            "trial_id": trial_id,
            "overrides": runs[0]["overrides"],
            "mean_best_mean": round(float(np.mean(best_means)), 2),
            "std_best_mean": round(float(np.std(best_means)), 2),
            "mean_final_mean": round(float(np.mean(final_means)), 2),
            "n_seeds": len(runs),
        })

    return sorted(aggregated, key=lambda x: x["mean_best_mean"], reverse=True)


def plot_results(aggregated: list[dict], out_dir: str, n_seeds: int) -> None:
    labels = [f"T{r['trial_id']:02d}" for r in aggregated]
    means = [r["mean_best_mean"] for r in aggregated]
    stds = [r["std_best_mean"]  for r in aggregated]
    colors = ["#2CA02C" if m >= 200 else "#5B9BD5" for m in means]

    fig, ax = plt.subplots(figsize=(max(12, len(labels) * 0.8), 5))
    bars = ax.bar(labels, means, yerr=stds, capsize=4,
                  color=colors, edgecolor="white",
                  error_kw={"ecolor": "#E05C2A", "lw": 1.5})
    ax.bar_label(bars, fmt="%.1f", padding=6, fontsize=8)
    ax.axhline(200, color="#E05C2A", linestyle="--", linewidth=1.5, label="Objectif (200)")
    ax.set_ylabel("Best mean100 (moyenne sur seeds)")
    ax.set_title(f"Random Search PPO — {len(aggregated)} trials × {n_seeds} seeds")
    ax.legend(fontsize=9)
    ax.grid(True, axis="y", alpha=0.3)
    fig.tight_layout()

    path = os.path.join(out_dir, "sweep_ppo_random.png")
    fig.savefig(path, dpi=150)
    plt.close(fig)
    print(f"\n[sweep_ppo] Plot -> {path}")


def save_csv(aggregated: list[dict], out_dir: str) -> str:
    param_keys = [k.split(".")[1] for k in PARAM_SPACE]
    fieldnames = ["trial_id", "mean_best_mean", "std_best_mean",
                  "mean_final_mean", "n_seeds"] + param_keys

    csv_path = os.path.join(out_dir, "sweep_ppo_random_results.csv")
    with open(csv_path, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        for r in aggregated:
            row = {
                "trial_id": r["trial_id"],
                "mean_best_mean": r["mean_best_mean"],
                "std_best_mean": r["std_best_mean"],
                "mean_final_mean": r["mean_final_mean"],
                "n_seeds": r["n_seeds"],
            }
            for k, v in r["overrides"].items():
                row[k.split(".")[1]] = fmt_val(v)
            writer.writerow(row)
    return csv_path


# ---------------------------------------------------------------------------
# CLI
# ---------------------------------------------------------------------------

def parse_args():
    parser = argparse.ArgumentParser(description="Random search PPO LunarLander")
    parser.add_argument("--config", type=str, default="ppo/configs/ppo_default.yaml")
    parser.add_argument("--episodes", type=int, default=800,
                        help="Episodes par job (défaut: 800)")
    parser.add_argument("--trials", type=int, default=N_TRIALS,
                        help=f"Nombre de configs aléatoires (défaut: {N_TRIALS})")
    parser.add_argument("--workers", type=int, default=None,
                        help="Workers parallèles (défaut: nb de cœurs)")
    parser.add_argument("--sampling-seed", type=int, default=42,
                        help="Seed pour le tirage des configs (reproductible)")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    base_cfg = load_config(args.config)

    out_dir = "results/ppo/sweep_ppo_random"
    Path(out_dir).mkdir(parents=True, exist_ok=True)

    jobs = build_jobs(base_cfg, args.episodes, out_dir, args.trials, args.sampling_seed)
    n_workers = args.workers or min(cpu_count(), len(jobs))
    n_combos = len(jobs) // len(SEEDS)

    print(f"[sweep_ppo] Random Search | {n_combos} configs × {len(SEEDS)} seeds = {len(jobs)} jobs")
    print(f"[sweep_ppo] Episodes/job  : {args.episodes} | Workers : {n_workers}")
    print(f"[sweep_ppo] Sampling seed : {args.sampling_seed}")
    print("[sweep_ppo] Espace de recherche :")
    for k, spec in PARAM_SPACE.items():
        print(f"  {k:25} : {spec}")
    print("=" * 60)

    with Pool(processes=n_workers) as pool:
        results = pool.map(run_job, jobs)

    aggregated = aggregate(results)

    csv_path = save_csv(aggregated, out_dir)

    print("\n[sweep_ppo] RESULTATS (triés par mean_best_mean)")
    print("=" * 80)
    print(f"  {'#':>3}  {'T':>4}  {'best':>8}  {'±':>6}  {'final':>8}  Hyperparamètres")
    print("-" * 80)
    for i, r in enumerate(aggregated):
        params = "  ".join(f"{k.split('.')[1]}={fmt_val(v)}" for k, v in r["overrides"].items())
        print(f"  #{i+1:2}  T{r['trial_id']:02d}  "
              f"{r['mean_best_mean']:>8.1f}  {r['std_best_mean']:>6.1f}  "
              f"{r['mean_final_mean']:>8.1f}  {params}")

    best = aggregated[0]
    print(f"\n[sweep_ppo] Meilleure config : T{best['trial_id']:02d}")
    print(f"           Overrides        : {best['overrides']}")
    print(f"\n[sweep_ppo] CSV -> {csv_path}")
    plot_results(aggregated, out_dir, len(SEEDS))
