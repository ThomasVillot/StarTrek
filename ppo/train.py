"""
train_ppo.py
Boucle d'entraînement PPO sur LunarLander-v3.

Même structure que train.py, adaptée pour PPO :
  - Pas de replay buffer : chaque épisode génère un rollout on-policy
  - Mise à jour après chaque épisode via PPOAgent.update()
  - Pas d'epsilon : l'exploration vient de la distribution stochastique

Usage :
    python train_ppo.py --config configs/ppo_default.yaml --seed 0
"""

import argparse
import os
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

import gymnasium as gym
import numpy as np
import torch

from ppo.agent.ppo import PPOAgent
from ppo.agent.rollout import VecRolloutBuffer
from shared.env.wrapper import _infer_termination_reason
from shared.utils.logger import Logger
from shared.utils.common import set_seed, load_config


def _record_snapshot(agent: PPOAgent, cfg: dict, run_name: str, ep: int) -> None:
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

    obs, _ = raw_env.reset(seed=0)
    while True:
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=agent.device).unsqueeze(0)
            logits, _  = agent.net(obs_t)
            action = int(logits.argmax(dim=1).item())
        obs, _, term, trunc, _ = raw_env.step(action)
        if term or trunc:
            break

    raw_env.close()


def train(cfg: dict, seed: int, run_name: str | None = None) -> dict:
    """
    Lance un run d'entraînement PPO avec N environnements parallèles.

    Un seul agent collecte steps_per_update steps depuis n_envs envs
    simultanément, puis fait une mise à jour PPO sur l'ensemble.
    Cela donne des gradients moins bruités qu'un seul épisode.

    Retourne : best_mean, solved_at, total_episodes, final_mean100
    """
    set_seed(seed)

    n_envs = cfg["algo"].get("n_envs", 4)
    steps_per_update = cfg["train"].get("steps_per_update", 256)

    def make_env():
        def _init():
            return gym.make(
                "LunarLander-v3",
                continuous=cfg["env"].get("continuous", False),
                enable_wind=cfg["env"].get("enable_wind", False),
            )
        return _init

    envs = gym.vector.SyncVectorEnv([make_env() for _ in range(n_envs)])
    obs, _ = envs.reset(seed=list(range(seed, seed + n_envs)))
    obs_dim = envs.single_observation_space.shape[0]
    n_actions = envs.single_action_space.n

    device = "cuda" if torch.cuda.is_available() else "cpu"

    agent = PPOAgent(
        obs_dim=obs_dim,
        n_actions=n_actions,
        lr=cfg["algo"]["lr"],
        gamma=cfg["algo"]["gamma"],
        gae_lambda=cfg["algo"]["gae_lambda"],
        clip_eps=cfg["algo"]["clip_eps"],
        value_coef=cfg["algo"]["value_coef"],
        entropy_coef=cfg["algo"]["entropy_coef"],
        n_epochs=cfg["algo"]["n_epochs"],
        batch_size=cfg["algo"]["batch_size"],
        max_grad_norm=cfg["algo"]["max_grad_norm"],
        hidden=cfg["algo"].get("hidden_size", 128),
        device=device,
    )
    print(f"[train_ppo] Device={device} | n_envs={n_envs} | steps_per_update={steps_per_update}")

    run_name = run_name or f"ppo_seed{seed}"
    logger = Logger(log_dir=cfg["paths"]["log_dir"], run_name=run_name)

    ckpt_dir = cfg["paths"].get("checkpoint_dir", "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)

    max_updates = cfg["train"]["max_episodes"]
    log_interval = cfg["train"]["log_interval"]
    save_interval = cfg["train"].get("save_interval", max_updates + 1)
    target_score = cfg["train"]["target_score"]
    min_ep_for_best = cfg["train"].get("min_ep_for_best", 100)
    video_interval = cfg["train"].get("video_interval", 0)

    best_mean = -float("inf")
    solved_at = None
    lr_init = cfg["algo"]["lr"]
    total_ep = 0

    ep_returns = np.zeros(n_envs, dtype=np.float32)
    ep_lengths = np.zeros(n_envs, dtype=np.int32)
    rollout = VecRolloutBuffer(n_envs, steps_per_update)

    for update in range(1, max_updates + 1):
        frac = max(0.1, 1.0 - (update - 1) / max_updates)
        for pg in agent.optimizer.param_groups:
            pg["lr"] = lr_init * frac

        rollout.reset()
        ep_done_data = []

        for _ in range(steps_per_update):
            actions, log_probs, values = agent.select_action_batch(obs)
            next_obs, rewards, terminated, truncated, infos = envs.step(actions)
            dones = terminated | truncated

            rollout.push(obs, actions, log_probs, rewards, dones, values)
            ep_returns += rewards
            ep_lengths += 1

            for i in range(n_envs):
                if dones[i]:
                    final_obs = infos["final_observation"][i] if "final_observation" in infos else next_obs[i]
                    reason = _infer_termination_reason(
                        final_obs, rewards[i], bool(terminated[i]), bool(truncated[i])
                    )
                    ep_done_data.append((float(ep_returns[i]), int(ep_lengths[i]), reason))
                    ep_returns[i] = 0.0
                    ep_lengths[i] = 0

            obs = next_obs

        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=agent.device)
            _, last_v = agent.net(obs_t)
            last_values = last_v.squeeze(1).cpu().numpy()

        rollout_data = rollout.compute_gae(last_values, agent.gamma, agent.gae_lambda)
        metrics = agent.update(rollout_data)

        for ret, length, reason in ep_done_data:
            total_ep += 1
            logger.log_episode(
                episode=total_ep,
                ep_return=ret,
                ep_length=length,
                term_reason=reason,
                epsilon=0.0,
                loss=metrics["total_loss"],
            )

        mean100 = logger.last_n_mean(100)

        if update % log_interval == 0:
            last_end = ep_done_data[-1][2] if ep_done_data else "—"
            print(
                f"Update {update:>5} | episodes={total_ep:>5} | "
                f"mean100={mean100:>7.1f} | "
                f"loss={metrics['total_loss']:.4f} | "
                f"entropy={metrics['entropy']:.3f} | "
                f"end={last_end}"
            )

        if update % save_interval == 0:
            agent.save(os.path.join(ckpt_dir, f"{run_name}_ep{update}.pt"))

        if video_interval and update % video_interval == 0:
            _record_snapshot(agent, cfg, run_name, update)

        if total_ep >= min_ep_for_best and mean100 > best_mean:
            best_mean = mean100
            agent.save(os.path.join(ckpt_dir, f"{run_name}_best.pt"))

        if mean100 >= target_score and solved_at is None:
            solved_at = total_ep
            print(f"\n[train_ppo] Objectif atteint ! mean100={mean100:.1f} >= {target_score}")
            agent.save(os.path.join(ckpt_dir, f"{run_name}_solved.pt"))
            break

    envs.close()
    logger.summary()
    logger.plot_all()
    print(f"[train_ppo] Plots sauvegardés dans : {cfg['paths']['log_dir']}")

    return {
        "best_mean":      round(best_mean, 2),
        "solved_at":      solved_at,
        "total_episodes": total_ep,
        "final_mean100":  round(logger.last_n_mean(100), 2),
    }


def _train_seed(job: tuple) -> dict:
    cfg, seed = job
    return train(cfg, seed)


def parse_args():
    parser = argparse.ArgumentParser(description="Train PPO sur LunarLander")
    parser.add_argument("--config", type=str, default="ppo/configs/ppo_default.yaml")
    parser.add_argument("--seed",   type=int, default=None,
                        help="Une seule seed")
    parser.add_argument("--seeds",  type=int, nargs="+", default=None,
                        help="Plusieurs seeds en parallèle, ex: --seeds 0 1 2 3")
    return parser.parse_args()


if __name__ == "__main__":
    from datetime import datetime
    from multiprocessing import Pool, cpu_count

    args = parse_args()
    cfg  = load_config(args.config)

    ts = datetime.now().strftime("%Y-%m-%d_%Hh%M")
    cfg["paths"]["log_dir"] = os.path.join(cfg["paths"]["log_dir"], ts)
    cfg["paths"]["checkpoint_dir"] = os.path.join(cfg["paths"]["log_dir"], "checkpoints")
    cfg["paths"]["video_dir"] = os.path.join(cfg["paths"]["log_dir"], "videos")

    if args.seeds is not None:
        seeds = args.seeds
    elif args.seed is not None:
        seeds = [args.seed]
    else:
        seeds = [cfg["env"]["seed"]]

    print(f"[train_ppo] Config : {args.config}  |  seeds={seeds}  |  run_dir={cfg['paths']['log_dir']}")

    if len(seeds) == 1:
        train(cfg, seeds[0])
    else:
        n_workers = min(len(seeds), cpu_count())
        print(f"[train_ppo] {len(seeds)} seeds en parallèle ({n_workers} workers)")
        with Pool(processes=n_workers) as pool:
            pool.map(_train_seed, [(cfg, s) for s in seeds])
