"""
env/wrapper.py
Wrapper léger autour de gymnasium LunarLander-v3.

Rôle : simplifier l'interface de l'environnement pour le reste du code.
  - Expose reset() et step() avec des signatures épurées
  - Convertit automatiquement les observations en float32
  - Fusionne terminated et truncated en un seul booléen done
  - Déduit une raison de terminaison lisible via _infer_termination_reason

Raisons de terminaison possibles :
  "landed"      → les deux jambes touchent le sol avec reward positif
  "crash"       → reward <= -80 (collision violente)
  "out_of_view" → le lander sort du cadre visible
  "truncated"   → limite de steps atteinte (max_steps_per_ep)
  "sleep"       → aucun des cas ci-dessus (lander immobile, hors pad, etc.)
"""

import gymnasium as gym
import numpy as np

TERM_CRASH = "crash"
TERM_SLEEP = "sleep"        # lander immobile / score trop bas -> timeout
TERM_OOV = "out_of_view"  # hors du cadre
TERM_TRUNCATED = "truncated"    # max steps atteint
TERM_LANDED = "landed"       # atterrissage réussi


def _infer_termination_reason(obs: np.ndarray, reward: float,
                               terminated: bool, truncated: bool) -> str:
    """
    Déduit la raison de fin d'épisode à partir de l'observation et du reward.

    Ordre de priorité :
      1. truncated  → limite de steps atteinte (indépendant de l'état)
      2. out_of_view → le lander est sorti du cadre visible
      3. crash      → reward très négatif (collision)
      4. landed     → les deux jambes au sol avec reward positif
      5. sleep      → cas par défaut (lander posé hors pad, immobile, etc.)

    Obs layout : [x, y, vx, vy, theta, theta_dot, leg_left, leg_right]
    """
    if truncated:
        return TERM_TRUNCATED

    x, y = obs[0], obs[1]

    if abs(x) > 1.0 or y > 1.5:
        return TERM_OOV

    if reward <= -80:
        return TERM_CRASH

    left_leg, right_leg = obs[6], obs[7]
    if left_leg == 1.0 and right_leg == 1.0 and reward > 0:
        return TERM_LANDED

    return TERM_SLEEP


class LunarLanderEnv:
    """
    Wrapper léger autour de gymnasium LunarLander-v3.

    Pourquoi ce wrapper plutôt que d'utiliser gym.make directement ?
      - Interface simplifiée : reset()/step() sans gérer info/truncated
      - Observation toujours en float32 (requis par PyTorch)
      - done = terminated OR truncated (une seule valeur à tester)
      - Raison de terminaison incluse dans step() pour le logging

    Paramètres
    ----------
    seed            : seed pour la reproductibilité
    render_mode     : "rgb_array" pour sauvegarder des vidéos, None sinon
    continuous      : True = actions continues, False = discrètes (défaut)
    enable_wind     : active le vent (difficulté supplémentaire)
    wind_power      : intensité du vent (si enable_wind=True)
    turbulence_power: intensité de la turbulence (si enable_wind=True)
    """

    def __init__(
        self,
        seed: int = 0,
        render_mode: str | None = None,
        continuous: bool = False,
        enable_wind: bool = False,
        wind_power: float = 15.0,
        turbulence_power: float = 1.5,
    ):
        self.seed = seed
        self.continuous = continuous
        self._first_reset = True

        self._env = gym.make(
            "LunarLander-v3",
            render_mode=render_mode,
            continuous=continuous,
            enable_wind=enable_wind,
            wind_power=wind_power,
            turbulence_power=turbulence_power,
        )

        self.obs_dim = self._env.observation_space.shape[0]  # 8
        self.n_actions = (
            self._env.action_space.shape[0]   # continu : vecteur d'actions
            if continuous
            else self._env.action_space.n     # discret : 4 actions
        )

    def reset(self) -> np.ndarray:
        """Réinitialise l'épisode et retourne l'observation initiale (float32)."""
        if self._first_reset:
            obs, _ = self._env.reset(seed=self.seed)
            self._first_reset = False
        else:
            obs, _ = self._env.reset()
        return obs.astype(np.float32)

    def step(self, action) -> tuple[np.ndarray, float, bool, str]:
        """
        Exécute une action dans l'environnement.

        Retourne
        --------
        obs         : observation suivante (float32)
        reward      : récompense immédiate
        done        : True si l'épisode est terminé (terminated ou truncated)
        term_reason : raison lisible de la fin d'épisode ('' si pas fini)
        """
        obs, reward, terminated, truncated, _ = self._env.step(action)
        done = terminated or truncated
        term_reason = ""
        if done:
            term_reason = _infer_termination_reason(obs, reward, terminated, truncated)
        return obs.astype(np.float32), float(reward), done, term_reason

    def render(self):
        """Retourne un frame RGB (numpy array) si render_mode='rgb_array'."""
        return self._env.render()

    def close(self):
        """Ferme proprement l'environnement et libère les ressources."""
        self._env.close()

    @property
    def action_space(self):
        return self._env.action_space

    @property
    def observation_space(self):
        return self._env.observation_space