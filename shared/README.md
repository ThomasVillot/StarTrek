# shared/

Modules partagés entre les différents algorithmes du projet (DQN, PPO).

---

## Contenu

### `agent/network.py`
Architecture MLP commune. Définit `QNetwork` — un réseau fully-connected
(2 couches × 128 neurones, ReLU) utilisé par le DQN comme `online_net` et `target_net`.

### `env/wrapper.py`
Wrapper léger autour de `gymnasium LunarLander-v3`.
- Fusionne `terminated` et `truncated` en un seul booléen `done`
- Déduit la raison de fin d'épisode via `_infer_termination_reason` :
  - `crash` — collision (reward ≤ -80)
  - `out_of_view` — lander hors du cadre visible
  - `truncated` — limite de steps atteinte
  - `landed` — atterrissage réussi
  - `sleep` — cas par défaut (immobile hors pad, etc.)

### `utils/logger.py`
Logger d'entraînement. Enregistre les métriques épisode par épisode dans un CSV
et génère les plots PNG à la fin du run :
- `_returns.png` — courbe des returns + moyenne glissante
- `_ep_length.png` — longueur des épisodes + moyenne glissante
- `_epsilon.png` — décroissance d'epsilon
- `_loss.png` — loss de training (Huber)
- `_termination.png` — répartition des raisons de fin d'épisode

### `utils/common.py`
Utilitaires partagés : `load_config` (lecture YAML) et `set_seed` (fixe toutes
les sources d'aléatoire pour la reproductibilité).
