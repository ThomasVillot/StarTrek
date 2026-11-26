"""
agent/network.py
Définit l'architecture du réseau de neurones utilisé par le DQN.

Le réseau MLP (Multi-Layer Perceptron) prend en entrée l'observation de
l'environnement et produit une valeur Q pour chaque action possible.
C'est ce réseau qui est dupliqué en "online" et "target" dans DQNAgent.
"""

import torch
import torch.nn as nn


class MLP(nn.Module):
    """
    Réseau fully-connected à 2 couches cachées.

    Architecture : obs_dim → hidden → hidden → n_actions
    Activation   : ReLU entre chaque couche cachée.
    Sortie       : valeurs Q brutes (pas de softmax — on prend juste le max).

    Paramètres
    ----------
    obs_dim   : dimension du vecteur d'observation (8 pour LunarLander)
    n_actions : nombre d'actions discrètes (4 pour LunarLander)
    hidden    : taille des couches cachées (128 par défaut)
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
            nn.Linear(hidden, n_actions),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """Passe avant : retourne le vecteur de valeurs Q pour chaque action."""
        return self.net(x)


class ActorCritic(nn.Module):
    """
    Réseau Actor-Critic à backbone partagé pour PPO.

    Architecture :
      backbone    : obs_dim → hidden → hidden (ReLU)
      policy_head : hidden  → n_actions  (logits bruts)
      value_head  : hidden  → 1           (estimation de V(s))

    Le backbone partagé permet de réutiliser les mêmes features pour
    les deux estimations, ce qui réduit les paramètres et aligne
    les représentations de la politique et de la valeur.

    Paramètres
    ----------
    obs_dim   : dimension du vecteur d'observation
    n_actions : nombre d'actions discrètes
    hidden    : taille des couches cachées (128 par défaut)
    """

    def __init__(self, obs_dim: int, n_actions: int, hidden: int = 128):
        super().__init__()
        self.backbone = nn.Sequential(
            nn.Linear(obs_dim, hidden),
            nn.ReLU(),
            nn.Linear(hidden, hidden),
            nn.ReLU(),
        )
        self.policy_head = nn.Linear(hidden, n_actions)
        self.value_head = nn.Linear(hidden, 1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Retourne (logits d'action, valeur d'état V(s))."""
        features = self.backbone(x)
        return self.policy_head(features), self.value_head(features)
