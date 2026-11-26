"""
agent/rollout.py
Rollout Buffer pour PPO — collecte les transitions d'un épisode
et calcule les avantages via GAE (Generalized Advantage Estimation).

Différence avec ReplayBuffer :
  - On-policy : les données sont utilisées une seule fois puis jetées
  - Pas d'échantillonnage aléatoire : ordre chronologique pour le GAE
  - Stocke log_prob et value en plus de (obs, action, reward, done)
"""

import numpy as np

class VecRolloutBuffer:
    """
    Buffer PPO pour N environnements parallèles.

    push() accumule T steps depuis N envs (shape par step : (N, ...)).
    compute_gae() calcule le GAE indépendamment par env puis aplatit
    tout en (T*N, ...) pour passer directement à PPOAgent.update().
    """

    def __init__(self, n_envs: int, steps: int):
        self.n_envs = n_envs
        self.steps  = steps
        self.reset()

    def reset(self) -> None:
        self._obs = []
        self._actions = []
        self._log_probs = []
        self._rewards = []
        self._dones = []
        self._values = []

    def push(
        self,
        obs: np.ndarray,
        actions: np.ndarray,
        log_probs: np.ndarray,
        rewards: np.ndarray,
        dones: np.ndarray,
        values: np.ndarray,
    ) -> None:
        self._obs.append(obs.astype(np.float32))
        self._actions.append(np.array(actions, dtype=np.int64))
        self._log_probs.append(np.array(log_probs, dtype=np.float32))
        self._rewards.append(np.array(rewards, dtype=np.float32))
        self._dones.append(np.array(dones, dtype=np.float32))
        self._values.append(np.array(values, dtype=np.float32))

    def compute_gae(self, last_values: np.ndarray, gamma: float, gae_lambda: float) -> dict:
        """
        last_values : shape (N,) — V(s_T) pour chaque env (bootstrap).
        Le flag dones coupe le bootstrap et réinitialise le carry GAE aux bords d'épisode.
        """
        obs = np.stack(self._obs, axis=0)
        actions = np.stack(self._actions, axis=0)
        log_probs = np.stack(self._log_probs, axis=0)
        rewards = np.stack(self._rewards, axis=0)
        dones = np.stack(self._dones, axis=0)
        values = np.stack(self._values, axis=0)

        T = len(self._rewards)
        advantages = np.zeros((T, self.n_envs), dtype=np.float32)
        gae = np.zeros(self.n_envs, dtype=np.float32)

        for t in reversed(range(T)):
            if t == T - 1:
                next_val = last_values * (1.0 - dones[t])
            else:
                next_val = values[t + 1] * (1.0 - dones[t])
            delta = rewards[t] + gamma * next_val - values[t]
            gae = delta + gamma * gae_lambda * (1.0 - dones[t]) * gae
            advantages[t] = gae

        returns = advantages + values

        return {
            "obs": obs.reshape(T * self.n_envs, -1),
            "actions": actions.reshape(T * self.n_envs),
            "log_probs": log_probs.reshape(T * self.n_envs),
            "advantages": advantages.reshape(T * self.n_envs),
            "returns": returns.reshape(T * self.n_envs),
        }

    def __len__(self) -> int:
        return len(self._rewards)

    def __repr__(self) -> str:
        return f"VecRolloutBuffer(n_envs={self.n_envs}, size={len(self)})"
