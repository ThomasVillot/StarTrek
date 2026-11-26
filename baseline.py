"""
baseline.py
Deux politiques de référence avant d'entraîner quoi que ce soit.

Le random fait -182 en moyenne — c'est le plancher.
L'heuristique (règles if/else sur l'angle et la vitesse) fait -1543 — pire que
le random, parce qu'elle oscille et envoie le lander hors cadre.

Ces deux chiffres justifient pourquoi on a besoin du RL.

Usage :
    python baseline.py --episodes 200 --seed 0
"""

import argparse
import os

import numpy as np
import gymnasium as gym

from shared.env.wrapper import _infer_termination_reason
from shared.utils.logger import Logger



def random_policy(obs: np.ndarray, n_actions: int = 4) -> int:
    return np.random.randint(n_actions)


def heuristic_policy(obs: np.ndarray) -> int:
    x, y, vx, vy, theta, theta_dot, leg_l, leg_r = obs

    if theta > 0.2 or (theta > 0.1 and theta_dot > 0.1):
        return 1

    if theta < -0.2 or (theta < -0.1 and theta_dot < -0.1):
        return 3

    if vy < -0.5 or y > 0.5:
        return 2

    if abs(x) > 0.3:
        return 1 if x > 0 else 3

    return 0



def evaluate_policy(
    policy_fn,
    policy_name: str,
    n_episodes: int,
    seed: int,
    save_video: bool,
    video_dir: str,
) -> None:
    render_mode = "rgb_array" if save_video else None
    logger = Logger(log_dir="results", run_name=f"baseline_{policy_name}")

    raw_env = gym.make("LunarLander-v3", render_mode=render_mode)

    if save_video:
        os.makedirs(video_dir, exist_ok=True)
        raw_env = gym.wrappers.RecordVideo(
            raw_env,
            video_folder=video_dir,
            name_prefix=f"baseline_{policy_name}",
            episode_trigger=lambda ep: ep == 0,
        )

    print(f"\n{'='*50}")
    print(f" Policy : {policy_name}  ({n_episodes} episodes, seed={seed})")
    print(f"{'='*50}")

    for ep in range(1, n_episodes + 1):
        obs, _ = raw_env.reset(seed=seed + ep - 1)
        obs = obs.astype(np.float32)
        ep_return = 0.0
        ep_length = 0
        term_reason = ""

        while True:
            if policy_name == "random":
                action = policy_fn(obs, raw_env.action_space.n)
            else:
                action = policy_fn(obs)

            obs, reward, terminated, truncated, _ = raw_env.step(action)
            obs = obs.astype(np.float32)
            ep_return += reward
            ep_length += 1

            if terminated or truncated:
                term_reason = _infer_termination_reason(obs, reward, terminated, truncated)
                break

        logger.log_episode(
            episode=ep,
            ep_return=ep_return,
            ep_length=ep_length,
            term_reason=term_reason,
        )

        if ep % 20 == 0:
            recent = logger._rows[-20:]
            mean20 = sum(r["return"] for r in recent) / len(recent)
            print(
                f"  Ep {ep:>4} | return={ep_return:>8.1f} | "
                f"steps={ep_length:>4} | end={term_reason} | "
                f"mean20={mean20:>8.1f}"
            )

    raw_env.close()
    logger.summary()
    logger.plot_all()

    if save_video:
        print(f"  Vidéo sauvegardée -> {video_dir}/baseline_{policy_name}-*.mp4")



def parse_args():
    parser = argparse.ArgumentParser(description="Baseline LunarLander")
    parser.add_argument("--episodes", type=int, default=200)
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--save-video", action="store_true")
    parser.add_argument("--video-dir", type=str, default="videos")
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    evaluate_policy(
        policy_fn=random_policy,
        policy_name="random",
        n_episodes=args.episodes,
        seed=args.seed,
        save_video=args.save_video,
        video_dir=args.video_dir,
    )

    evaluate_policy(
        policy_fn=heuristic_policy,
        policy_name="heuristic",
        n_episodes=args.episodes,
        seed=args.seed,
        save_video=args.save_video,
        video_dir=args.video_dir,
    )
