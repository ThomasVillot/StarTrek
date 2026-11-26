"""
agent/ppo.py
Implémente PPO (Proximal Policy Optimization) avec :
  - Architecture Actor-Critic à backbone partagé
  - Clipped surrogate objective pour limiter les mises à jour trop grandes
  - GAE via RolloutBuffer
  - Bonus d'entropie pour maintenir l'exploration
  - Gradient clipping pour la stabilité

Référence : Schulman et al., "Proximal Policy Optimization Algorithms", 2017.
"""

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.distributions import Categorical

from shared.agent.network import ActorCritic


class PPOAgent:
    """
    Agent PPO discret pour environnements à observations continues.

    Paramètres
    ----------
    obs_dim      : dimension du vecteur d'observation
    n_actions    : nombre d'actions discrètes disponibles
    lr           : learning rate de l'optimiseur Adam
    gamma        : facteur d'actualisation des récompenses futures
    gae_lambda   : coefficient λ pour le GAE (biais-variance tradeoff)
    clip_eps     : ε du clipping PPO — limite le ratio π_new/π_old dans [1-ε, 1+ε]
    value_coef   : poids de la value loss dans la loss totale
    entropy_coef : poids du bonus d'entropie (favorise l'exploration)
    n_epochs     : nombre de passes d'optimisation par rollout
    batch_size   : taille des minibatches lors des passes
    max_grad_norm: norme maximale pour le gradient clipping
    hidden       : taille des couches cachées du réseau
    device       : "cpu" ou "cuda"
    """

    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 3e-4,
        gamma: float = 0.99,
        gae_lambda: float = 0.95,
        clip_eps: float = 0.2,
        value_coef: float = 0.5,
        entropy_coef: float = 0.01,
        n_epochs: int = 10,
        batch_size: int = 64,
        max_grad_norm: float = 0.5,
        hidden: int = 128,
        device: str = "cpu",
    ):
        self.gamma = gamma
        self.gae_lambda = gae_lambda
        self.clip_eps = clip_eps
        self.value_coef = value_coef
        self.entropy_coef = entropy_coef
        self.n_epochs = n_epochs
        self.batch_size = batch_size
        self.max_grad_norm = max_grad_norm
        self.device = torch.device(device)

        self.net = ActorCritic(obs_dim, n_actions, hidden).to(self.device)
        self.optimizer = optim.Adam(self.net.parameters(), lr=lr)

    # ------------------------------------------------------------------
    # Sélection d'action (stochastique)
    # ------------------------------------------------------------------

    def select_action(self, obs: np.ndarray) -> tuple[int, float, float]:
        """
        Échantillonne une action depuis la politique courante.

        Contrairement au DQN (epsilon-greedy), PPO est toujours stochastique :
        l'exploration vient de la distribution elle-même, pas d'un epsilon.

        Retourne (action, log_prob, value) pour les stocker dans le RolloutBuffer.
        """
        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            logits, value = self.net(obs_t)
            dist = Categorical(logits=logits)
            action = dist.sample()
            return int(action.item()), float(dist.log_prob(action).item()), float(value.item())

    def select_action_batch(self, obs_batch: np.ndarray) -> tuple:
        """
        Sélectionne des actions pour N envs en parallèle.

        obs_batch : shape (N, obs_dim)
        Retourne (actions, log_probs, values) chacun de shape (N,).
        """
        with torch.no_grad():
            obs_t = torch.tensor(obs_batch, dtype=torch.float32, device=self.device)
            logits, value = self.net(obs_t)
            dist = Categorical(logits=logits)
            actions = dist.sample()
            log_probs = dist.log_prob(actions)
            return (
                actions.cpu().numpy(),
                log_probs.cpu().numpy(),
                value.squeeze(1).cpu().numpy(),
            )

    # ------------------------------------------------------------------
    # Mise à jour des paramètres (n_epochs passes sur le rollout)
    # ------------------------------------------------------------------

    def update(self, rollout: dict) -> dict:
        """
        Effectue n_epochs passes d'optimisation sur le rollout collecté.

        Clipped surrogate objective :
            r_t = π_new(a|s) / π_old(a|s)
            L = E[ min(r_t · A_t,  clip(r_t, 1-ε, 1+ε) · A_t) ]

        Le clipping empêche la politique de trop s'éloigner de l'ancienne
        en une seule mise à jour — c'est la contribution centrale de PPO.

        Loss totale : -L_clip + c1 · L_value - c2 · H[π]
        """
        obs = torch.tensor(rollout["obs"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(rollout["actions"], dtype=torch.long, device=self.device)
        old_lp = torch.tensor(rollout["log_probs"], dtype=torch.float32, device=self.device)
        advantages = torch.tensor(rollout["advantages"], dtype=torch.float32, device=self.device)
        returns = torch.tensor(rollout["returns"], dtype=torch.float32, device=self.device)

        advantages = (advantages - advantages.mean()) / (advantages.std() + 1e-8)

        n = len(obs)
        metrics = {"policy_loss": 0.0, "value_loss": 0.0, "entropy": 0.0, "total_loss": 0.0}
        n_updates = 0

        for _ in range(self.n_epochs):
            idx = torch.randperm(n, device=self.device)
            for start in range(0, n, self.batch_size):
                mb = idx[start:start + self.batch_size]

                logits, values = self.net(obs[mb])
                dist = Categorical(logits=logits)
                new_lp = dist.log_prob(actions[mb])
                entropy = dist.entropy().mean()

                ratio = (new_lp - old_lp[mb]).exp()
                adv_mb = advantages[mb]
                surr1 = ratio * adv_mb
                surr2 = ratio.clamp(1.0 - self.clip_eps, 1.0 + self.clip_eps) * adv_mb
                policy_loss = -torch.min(surr1, surr2).mean()
                value_loss = 0.5 * (values.squeeze(1) - returns[mb]).pow(2).mean()
                loss = policy_loss + self.value_coef * value_loss - self.entropy_coef * entropy

                self.optimizer.zero_grad()
                loss.backward()
                nn.utils.clip_grad_norm_(self.net.parameters(), self.max_grad_norm)
                self.optimizer.step()

                metrics["policy_loss"] += policy_loss.item()
                metrics["value_loss"] += value_loss.item()
                metrics["entropy"] += entropy.item()
                metrics["total_loss"]  += loss.item()
                n_updates += 1

        for k in metrics:
            metrics[k] /= n_updates

        return metrics

    # ------------------------------------------------------------------
    # Sauvegarde / chargement de checkpoint
    # ------------------------------------------------------------------

    def save(self, path: str) -> None:
        torch.save({
            "net": self.net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "obs_dim": self.net.backbone[0].in_features,
            "n_actions": self.net.policy_head.out_features,
        }, path)

    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.net.load_state_dict(ckpt["net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
