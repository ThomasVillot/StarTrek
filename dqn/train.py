"""
train.py
Boucle d'entraînement principale du DQN sur LunarLander-v3.

Rôle : connecter tous les composants (env, agent, buffer, logger) et
       exécuter la boucle épisode par épisode jusqu'à convergence ou
       jusqu'à max_episodes.

Comportement clé :
  - L'agent commence à apprendre dès que le buffer contient min_size transitions
  - Le meilleur checkpoint (selon mean100) est sauvegardé en continu
  - L'entraînement s'arrête dès que mean100 >= target_score (early stopping)
  - La fonction train() est importable par hyperparameter_sweep.py

Usage :
    python train.py --config configs/default.yaml --seed 0
"""

import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import numpy as np
import torch

from shared.env.wrapper import LunarLanderEnv
from dqn.agent.dqn import DQNAgent
from dqn.agent.replay import ReplayBuffer
from shared.utils.logger import Logger
from shared.utils.common import set_seed, load_config


def _record_snapshot(agent: DQNAgent, cfg: dict, run_name: str, ep: int) -> None:
    """Record one greedy episode to videos/training/<run_name>/epXXXX.mp4."""
    video_dir = os.path.join(cfg["paths"].get("video_dir", "videos"), "training", run_name)
    os.makedirs(video_dir, exist_ok=True)

    raw_env = gym.make(
        "LunarLander-v3",
        render_mode="rgb_array",
        continuous=cfg["env"].get("continuous", False),
        enable_wind=cfg["env"].get("enable_wind", False),
    )
    raw_env = gym.wrappers.RecordVideo(
        raw_env,
        video_folder=video_dir,
        name_prefix=f"ep{ep:04d}",
        episode_trigger=lambda e: e == 0,
        disable_logger=True,
    )

    saved_eps = agent.epsilon
    agent.epsilon = 0.0

    obs, _ = raw_env.reset(seed=0)
    while True:
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32,
                                 device=agent.device).unsqueeze(0)
            action = int(agent.online_net(obs_t).argmax(dim=1).item())
        obs, _, term, trunc, _ = raw_env.step(action)
        if term or trunc:
            break

    raw_env.close()
    agent.epsilon = saved_eps


def train(cfg: dict, seed: int, run_name: str | None = None) -> dict:
    """
    Lance un run d'entraînement complet.

    Paramètres
    ----------
    cfg      : dictionnaire de configuration (issu d'un fichier YAML)
    seed     : seed pour la reproductibilité
    run_name : nom du run (préfixe des fichiers CSV/PNG/checkpoints).
               Si None, utilise "dqn_seed{seed}".

    Retourne
    --------
    dict avec les métriques du run :
        best_mean      : meilleur mean100 atteint
        solved_at      : épisode auquel target_score a été atteint (None si non résolu)
        total_episodes : nombre total d'épisodes joués
        final_mean100  : mean100 au dernier épisode
    """
    set_seed(seed)

    env = LunarLanderEnv(
        seed=seed,
        continuous=cfg["env"]["continuous"],
        enable_wind=cfg["env"]["enable_wind"],
    )
    buffer = ReplayBuffer(capacity=cfg["buffer"]["capacity"], seed=seed)
    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = DQNAgent(
        obs_dim=env.obs_dim,
        n_actions=env.n_actions,
        lr=cfg["algo"]["lr"],
        gamma=cfg["algo"]["gamma"],
        epsilon_start=cfg["algo"]["epsilon_start"],
        epsilon_end=cfg["algo"]["epsilon_end"],
        epsilon_decay=cfg["algo"]["epsilon_decay"],
        tau=cfg["algo"]["tau"],
        hidden=cfg["algo"].get("hidden_size", 128),
        device=device,
    )
    print(f"[train] Device : {device}")
    print(f"[train] Replay buffer capacity : {cfg['buffer']['capacity']}")
    print(f"[train] Soft update tau : {cfg['algo']['tau']}")

    run_name = run_name or f"dqn_seed{seed}"
    logger = Logger(log_dir=cfg["paths"]["log_dir"], run_name=run_name)

    ckpt_dir = cfg["paths"].get("checkpoint_dir", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    max_episodes = cfg["train"]["max_episodes"]
    max_steps_per_ep = cfg["train"]["max_steps_per_ep"]
    batch_size = cfg["algo"]["batch_size"]
    min_buffer = cfg["buffer"]["min_size"]
    log_interval = cfg["train"]["log_interval"]
    save_interval = cfg["train"].get("save_interval", max_episodes + 1)
    target_score = cfg["train"]["target_score"]
    min_ep_for_best = cfg["train"].get("min_ep_for_best", 100)

    video_interval = cfg["train"].get("video_interval", 0)

    best_mean = -float("inf")
    solved_at = None

    for ep in range(1, max_episodes + 1):
        obs = env.reset()
        ep_return, ep_loss, ep_length, n_updates = 0.0, 0.0, 0, 0
        term_reason = ""

        for _ in range(max_steps_per_ep):
            action = agent.select_action(obs)
            next_obs, reward, done, term_reason = env.step(action)
            buffer.push(obs, action, reward, next_obs, done)
            obs = next_obs
            ep_return += reward
            ep_length += 1

            if buffer.is_ready(min_buffer):
                loss = agent.update(buffer.sample(batch_size))
                ep_loss += loss
                n_updates += 1

            if done:
                break

        agent.decay_epsilon()
        mean_loss = ep_loss / n_updates if n_updates > 0 else float("nan")
        logger.log_episode(
            episode=ep,
            ep_return=ep_return,
            ep_length=ep_length,
            term_reason=term_reason,
            epsilon=agent.epsilon,
            loss=mean_loss,
        )

        mean100 = logger.last_n_mean(100)

        if ep % log_interval == 0:
            print(
                f"Ep {ep:>5} | return={ep_return:>8.1f} | "
                f"mean100={mean100:>7.1f} | "
                f"eps={agent.epsilon:.3f} | "
                f"loss={mean_loss:.4f} | "
                f"buf={len(buffer):>6} | end={term_reason}"
            )

        if ep % save_interval == 0:
            agent.save(os.path.join(ckpt_dir, f"{run_name}_ep{ep}.pt"))

        if video_interval and ep % video_interval == 0:
            _record_snapshot(agent, cfg, run_name, ep)

        if ep >= min_ep_for_best and mean100 > best_mean:
            best_mean = mean100
            agent.save(os.path.join(ckpt_dir, f"{run_name}_best.pt"))

        if mean100 >= target_score and solved_at is None:
            solved_at = ep
            print(f"\n[train] Objectif atteint ! mean100={mean100:.1f} >= {target_score}")
            agent.save(os.path.join(ckpt_dir, f"{run_name}_solved.pt"))

    env.close()
    logger.summary()
    logger.plot_all()
    print(f"[train] Plots sauvegardés dans : {cfg['paths']['log_dir']}")

    return {
        "best_mean": round(best_mean, 2),
        "solved_at": solved_at,
        "total_episodes": ep,
        "final_mean100": round(logger.last_n_mean(100), 2),
    }


def parse_args():
    parser = argparse.ArgumentParser(description="Train DQN sur LunarLander")
    parser.add_argument("--config", type=str, default="dqn/configs/default.yaml")
    parser.add_argument("--seed",   type=int, default=None,
                        help="Override la seed de la config (une seule seed)")
    parser.add_argument("--seeds",  type=int, nargs="+", default=None,
                        help="Lancer plusieurs seeds, ex: --seeds 0 1 2 3")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()
    cfg = load_config(args.config)

    if args.seeds is not None:
        seeds = args.seeds
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [cfg["env"]["seed"]]

    for seed in seeds:
        print(f"\n{'='*60}")
        print(f"[train] Config : {args.config}  |  seed={seed}  |  run_dir={cfg['paths']['log_dir']}")
        print(f"{'='*60}")
        train(cfg, seed)
