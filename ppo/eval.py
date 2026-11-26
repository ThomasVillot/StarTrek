"""
eval_ppo.py
Évaluation d'un agent PPO entraîné sur LunarLander-v3.

Deux modes :
  - Single checkpoint : évalue un fichier .pt sur N épisodes et affiche
    mean +/- 95% CI.
  - Multi-seed (--multi-seed) : évalue le meilleur checkpoint de chaque
    seed (0 à 4) et agrège les résultats dans un CSV.

L'agent joue en mode greedy (argmax des logits) : pas d'exploration.

Usage:
    python eval_ppo.py --checkpoint checkpoints/ppo_seed0_best.pt --episodes 100
    python eval_ppo.py --checkpoint checkpoints/ppo_seed0_best.pt --save-video
    python eval_ppo.py --multi-seed --config configs/ppo_default.yaml --episodes 100
"""

import argparse
import csv
import math
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import numpy as np
import torch
import yaml
import gymnasium as gym

Z_95 = 1.96

from ppo.agent.ppo import PPOAgent


def greedy_action(agent: PPOAgent, obs: np.ndarray) -> int:
    """Sélectionne l'action avec le logit maximal (pure exploitation)."""
    with torch.no_grad():
        obs_t = torch.tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
        logits, _  = agent.net(obs_t)
        return int(logits.argmax(dim=1).item())


def evaluate_checkpoint(
    checkpoint_path: str,
    cfg_env: dict,
    n_episodes: int,
    seed: int,
    video_dir: str | None = None,
    run_name: str = "eval_ppo",
    n_videos: int = 1,
) -> dict:
    """
    Charge un checkpoint PPO et évalue l'agent sur n_episodes.

    Retourne un dict : mean, std, ci95, min, max, returns, ep_lengths
    """
    device = "cuda" if torch.cuda.is_available() else "cpu"
    ckpt = torch.load(checkpoint_path, map_location=device, weights_only=False)

    obs_dim = ckpt["obs_dim"]
    n_actions = ckpt["n_actions"]

    agent = PPOAgent(obs_dim=obs_dim, n_actions=n_actions, device=device)
    agent.net.load_state_dict(ckpt["net"])
    agent.net.eval()

    render_mode = "rgb_array" if video_dir else None

    raw_env = gym.make(
        "LunarLander-v3",
        render_mode=render_mode,
        continuous=cfg_env.get("continuous", False),
        enable_wind=cfg_env.get("enable_wind", False),
    )

    if video_dir:
        os.makedirs(video_dir, exist_ok=True)
        raw_env = gym.wrappers.RecordVideo(
            raw_env,
            video_folder=video_dir,
            name_prefix=run_name,
            episode_trigger=lambda ep: ep < n_videos,
            disable_logger=True,
        )

    returns = []
    ep_lengths = []

    for ep in range(n_episodes):
        obs, _ = raw_env.reset(seed=seed + ep)
        ep_return = 0.0
        ep_length = 0

        while True:
            action = greedy_action(agent, obs.astype(np.float32))
            obs, reward, terminated, truncated, _ = raw_env.step(action)
            ep_return += reward
            ep_length += 1
            if terminated or truncated:
                break

        returns.append(ep_return)
        ep_lengths.append(ep_length)

    raw_env.close()

    arr = np.array(returns)
    mean = float(arr.mean())
    std = float(arr.std())
    ci95 = Z_95 * std / math.sqrt(n_episodes)

    return {
        "mean": mean,
        "std": std,
        "ci95": ci95,
        "min": float(arr.min()),
        "max": float(arr.max()),
        "returns": returns,
        "ep_lengths": ep_lengths,
    }


def multi_seed_eval(
    cfg: dict,
    seeds: list[int],
    n_episodes: int,
    ckpt_template: str,
    out_csv: str,
    video_dir: str | None = None,
) -> dict:
    """
    Évalue le meilleur checkpoint de chaque seed et agrège les résultats.
    ckpt_template doit contenir '{seed}', ex: "checkpoints/ppo_seed{seed}_best.pt"
    """
    all_means = []
    rows      = []

    for seed in seeds:
        path = ckpt_template.format(seed=seed)
        if not os.path.exists(path):
            print(f"[eval_ppo] Checkpoint introuvable : {path} — seed {seed} ignorée")
            continue

        print(f"[eval_ppo] Seed {seed} <- {path}")
        vid = os.path.join(video_dir, f"seed{seed}") if video_dir else None
        res = evaluate_checkpoint(
            checkpoint_path=path,
            cfg_env=cfg["env"],
            n_episodes=n_episodes,
            seed=seed,
            video_dir=vid,
            run_name=f"eval_ppo_seed{seed}",
            n_videos=3,
        )

        all_means.append(res["mean"])
        rows.append({
            "seed": seed,
            "mean": round(res["mean"], 2),
            "std": round(res["std"], 2),
            "ci95": round(res["ci95"],2),
            "min": round(res["min"],  2),
            "max": round(res["max"], 2),
        })
        print(
            f"  mean={res['mean']:.1f} +/- {res['ci95']:.1f} (95% CI) | "
            f"min={res['min']:.1f} | max={res['max']:.1f}"
        )

    arr = np.array(all_means)
    agg_mean = float(arr.mean())
    agg_ci95 = Z_95 * float(arr.std()) / math.sqrt(len(arr)) if len(arr) > 1 else 0.0
    rows.append({
        "seed": "ALL",
        "mean": round(agg_mean, 2),
        "std": round(float(arr.std()), 2),
        "ci95": round(agg_ci95, 2),
        "min": round(float(arr.min()), 2),
        "max": round(float(arr.max()), 2),
    })

    os.makedirs(os.path.dirname(out_csv) or ".", exist_ok=True)
    with open(out_csv, "w", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=["seed", "mean", "std", "ci95", "min", "max"])
        writer.writeheader()
        writer.writerows(rows)

    print(f"\n[eval_ppo] Agrégation sur {len(all_means)} seeds :")
    print(f"  mean={agg_mean:.1f} +/- {agg_ci95:.1f} (95% CI inter-seeds)")
    print(f"[eval_ppo] CSV -> {out_csv}")

    return {"mean": agg_mean, "ci95": agg_ci95, "rows": rows}


def parse_args():
    p = argparse.ArgumentParser(description="Evaluation PPO LunarLander")
    p.add_argument("--checkpoint", type=str, default=None)
    p.add_argument("--config", type=str, default="ppo/configs/ppo_default.yaml")
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-video", action="store_true")
    p.add_argument("--video-dir", type=str, default="videos/eval_ppo")
    p.add_argument("--n-videos", type=int, default=1)
    p.add_argument("--out-csv", type=str, default="results/eval_ppo_results.csv")
    p.add_argument("--multi-seed", action="store_true")
    p.add_argument("--ckpt-template", type=str, default="checkpoints/ppo_seed{seed}_best.pt")
    return p.parse_args()


if __name__ == "__main__":
    args = parse_args()

    with open(args.config) as f:
        cfg = yaml.safe_load(f)

    if args.multi_seed:
        multi_seed_eval(
            cfg=cfg,
            seeds=list(range(5)),
            n_episodes=args.episodes,
            ckpt_template=args.ckpt_template,
            out_csv=args.out_csv,
            video_dir=args.video_dir if args.save_video else None,
        )

    elif args.checkpoint:
        vid = args.video_dir if args.save_video else None
        res = evaluate_checkpoint(
            checkpoint_path=args.checkpoint,
            cfg_env=cfg["env"],
            n_episodes=args.episodes,
            seed=args.seed,
            video_dir=vid,
            run_name="eval_ppo",
            n_videos=args.n_videos,
        )
        print(
            f"[eval_ppo] {args.episodes} episodes | "
            f"mean={res['mean']:.1f} +/- {res['ci95']:.1f} (95% CI) | "
            f"min={res['min']:.1f} | max={res['max']:.1f}"
        )

        os.makedirs(os.path.dirname(args.out_csv) or ".", exist_ok=True)
        with open(args.out_csv, "w", newline="") as f:
            writer = csv.DictWriter(
                f, fieldnames=["seed", "mean", "std", "ci95", "min", "max"])
            writer.writeheader()
            writer.writerow({
                "seed": args.seed,
                "mean": round(res["mean"], 2),
                "std": round(res["std"], 2),
                "ci95": round(res["ci95"], 2),
                "min": round(res["min"], 2),
                "max": round(res["max"], 2),
            })
        print(f"[eval_ppo] CSV -> {args.out_csv}")

    else:
        print("Spécifie --checkpoint <path> ou --multi-seed")
