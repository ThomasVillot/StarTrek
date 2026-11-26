import random
from collections import deque

import numpy as np


# Le ReplayBuffer est la mémoire de l'agent : il stocke tout ce que l'agent a vécu
# (actions, récompenses, situations) pour pouvoir s'en souvenir et apprendre dessus plus tard.
# Sans cette mémoire, l'agent oublierait chaque expérience dès qu'elle est passée.
class ReplayBuffer:

    # Paramètres :
    #   capacity — combien d'expériences maximum on garde en mémoire
    #              quand la mémoire est pleine, les plus anciennes sont effacées
    #   seed     — permet de fixer le hasard pour avoir des résultats reproductibles
    def __init__(self, capacity: int = 100_000, seed: int = 0):
        self.capacity = capacity
        self._buffer: deque = deque(maxlen=capacity)
        self._rng = random.Random(seed)

    # Ajoute une nouvelle expérience dans la mémoire.
    # Une expérience c'est : la situation de départ, l'action choisie,
    # la récompense reçue, la situation d'après, et si la partie s'est terminée.
    def push(
        self,
        obs: np.ndarray,
        action: int,
        reward: float,
        next_obs: np.ndarray,
        done: bool,
    ) -> None:
        self._buffer.append((
            obs.astype(np.float32),
            int(action),
            float(reward),
            next_obs.astype(np.float32),
            float(done),
        ))

    # Pioche un groupe d'expériences au hasard dans la mémoire.
    # On ne prend pas les expériences dans l'ordre pour éviter que l'agent
    # apprenne des mauvaises habitudes liées à l'ordre dans lequel il les a vécues.
    def sample(self, batch_size: int) -> dict:
        if len(self._buffer) < batch_size:
            raise ValueError(
                f"Pas assez de transitions dans le buffer : "
                f"{len(self._buffer)} < {batch_size}"
            )

        batch = self._rng.sample(self._buffer, batch_size)
        obs, actions, rewards, next_obs, dones = zip(*batch)

        return {
            "obs": np.array(obs, dtype=np.float32),
            "actions": np.array(actions, dtype=np.int64),
            "rewards": np.array(rewards, dtype=np.float32),
            "next_obs": np.array(next_obs, dtype=np.float32),
            "dones": np.array(dones, dtype=np.float32),
        }

    # Retourne le nombre d'expériences actuellement stockées en mémoire.
    def __len__(self) -> int:
        return len(self._buffer)

    # Indique si la mémoire contient assez d'expériences pour commencer à apprendre.
    # On attend d'avoir un minimum avant de lancer l'apprentissage pour que
    # les groupes tirés au hasard soient suffisamment variés.
    def is_ready(self, min_size: int) -> bool:
        return len(self._buffer) >= min_size

    def __repr__(self) -> str:
        return f"ReplayBuffer(capacity={self.capacity}, size={len(self)})"
