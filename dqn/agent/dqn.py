import random

import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
import torch.nn.functional as F

from shared.agent.network import MLP


# C'est le cerveau de l'agent : il décide quoi faire, apprend de ses erreurs
# et peut sauvegarder sa progression. Il utilise deux réseaux pour apprendre
# de façon stable — l'un apprend activement, l'autre sert de référence fixe.
class DQNAgent:

    # Paramètres de configuration de l'agent :
    #   obs_dim       — combien de chiffres décrivent l'état du jeu (position, vitesse, etc.)
    #   n_actions     — combien d'actions différentes l'agent peut faire
    #   lr            — à quelle vitesse l'agent apprend (trop vite = instable, trop lent = long)
    #   gamma         — à quel point l'agent pense au futur (proche de 1 = vision long terme)
    #   epsilon_start — au début, l'agent fait 100% d'actions aléatoires pour explorer
    #   epsilon_end   — à la fin de l'exploration, il garde 1% d'aléatoire pour ne pas se bloquer
    #   epsilon_decay — combien d'actions avant de passer de l'exploration à l'exploitation
    #   tau           — à quelle vitesse le réseau de référence suit le réseau qui apprend
    #   hidden        — la taille interne des réseaux de neurones
    #   device        — où faire tourner les calculs : "cpu" ou "cuda" (carte graphique)
    def __init__(
        self,
        obs_dim: int,
        n_actions: int,
        lr: float = 1e-3,
        gamma: float = 0.99,
        epsilon_start: float = 1.0,
        epsilon_end: float = 0.01,
        epsilon_decay: float = 0.99,
        tau: float = 1e-3,
        hidden: int = 128,
        device: str = "cpu",
    ):
        self.n_actions = n_actions
        self.gamma = gamma
        self.epsilon = epsilon_start
        self.epsilon_start = epsilon_start
        self.epsilon_end = epsilon_end
        self.epsilon_decay = epsilon_decay
        self.tau = tau
        self.device = torch.device(device)
        self.steps_done = 0
        self.online_net = MLP(obs_dim, n_actions, hidden).to(self.device)
        self.target_net = MLP(obs_dim, n_actions, hidden).to(self.device)
        self.target_net.load_state_dict(self.online_net.state_dict())
        self.target_net.eval()
        self.optimizer = optim.Adam(self.online_net.parameters(), lr=lr)

    # Choisit quoi faire dans la situation actuelle.
    # Au début de l'entraînement l'agent agit au hasard pour découvrir l'environnement.
    # Plus il joue, plus il fait confiance à ce qu'il a appris pour choisir la meilleure action.
    def decay_epsilon(self) -> None:
        self.epsilon = max(self.epsilon * self.epsilon_decay, self.epsilon_end)

    def select_action(self, obs: np.ndarray) -> int:
        self.steps_done += 1

        if random.random() < self.epsilon:
            return random.randrange(self.n_actions)

        with torch.no_grad():
            obs_t = torch.tensor(obs, dtype=torch.float32, device=self.device).unsqueeze(0)
            return int(self.online_net(obs_t).argmax(dim=1).item())

    # Fait apprendre l'agent à partir d'un groupe d'expériences passées.
    # On compare ce que l'agent pensait être la bonne action à ce qu'il aurait dû faire,
    # puis on corrige ses erreurs. Plus l'écart est grand, plus la correction est importante.
    # Retourne l'écart moyen (loss) pour suivre la progression de l'apprentissage.
    def update(self, batch: dict) -> float:
        obs = torch.tensor(batch["obs"], dtype=torch.float32, device=self.device)
        actions = torch.tensor(batch["actions"], dtype=torch.long, device=self.device)
        rewards = torch.tensor(batch["rewards"], dtype=torch.float32, device=self.device)
        next_obs = torch.tensor(batch["next_obs"], dtype=torch.float32, device=self.device)
        dones = torch.tensor(batch["dones"], dtype=torch.float32, device=self.device)

        q_pred = self.online_net(obs).gather(1, actions.unsqueeze(1)).squeeze(1)

        with torch.no_grad():
            q_next = self.target_net(next_obs).max(dim=1).values
            q_target = rewards + self.gamma * q_next * (1.0 - dones)

        loss = F.smooth_l1_loss(q_pred, q_target)
        self.optimizer.zero_grad()
        loss.backward()
        nn.utils.clip_grad_norm_(self.online_net.parameters(), max_norm=10.0)
        self.optimizer.step()
        self._soft_update()

        return loss.item()

    # Met à jour doucement le réseau de référence pour qu'il reste proche
    # du réseau qui apprend, sans changer trop vite et déstabiliser l'apprentissage.
    def _soft_update(self) -> None:
        for tp, op in zip(self.target_net.parameters(), self.online_net.parameters()):
            tp.data.copy_(self.tau * op.data + (1.0 - self.tau) * tp.data)

    # Sauvegarde tout ce que l'agent a appris dans un fichier.
    # Comme un point de sauvegarde dans un jeu vidéo — on peut tout arrêter
    # et reprendre plus tard exactement là où on en était.
    def save(self, path: str) -> None:
        torch.save({
            "online_net": self.online_net.state_dict(),
            "target_net": self.target_net.state_dict(),
            "optimizer": self.optimizer.state_dict(),
            "steps_done": self.steps_done,
            "epsilon": self.epsilon,
            "obs_dim": self.online_net.net[0].in_features,
            "n_actions": self.online_net.net[-1].out_features,
        }, path)

    # Recharge une sauvegarde pour que l'agent reprenne exactement où il s'était arrêté,
    # avec la même progression et le même niveau d'exploration.
    def load(self, path: str) -> None:
        ckpt = torch.load(path, map_location=self.device)
        self.online_net.load_state_dict(ckpt["online_net"])
        self.target_net.load_state_dict(ckpt["target_net"])
        self.optimizer.load_state_dict(ckpt["optimizer"])
        self.steps_done = ckpt["steps_done"]
        self.epsilon = ckpt["epsilon"]
