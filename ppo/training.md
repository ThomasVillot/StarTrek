# Entraînement PPO — Boucle et décisions d'implémentation

## Architecture générale

Un seul agent apprend depuis **4 environnements parallèles**. À chaque update, 256 steps sont collectés dans chaque environnement, ce qui donne **1024 transitions** par mise à jour de politique. Une fois collectées, les transitions sont passées au VecRolloutBuffer qui calcule les avantages, puis l'agent fait sa mise à jour PPO.

---

## Pourquoi des environnements vectorisés ?

### Le problème avec un seul épisode

Avec la boucle originale (1 env, 1 épisode par update) :
- Un épisode LunarLander dure ~300-600 steps → ~500 transitions par update
- Ces 500 transitions viennent toutes du **même épisode, même seed** → forte corrélation
- Le gradient estimé est bruité : il reflète la chance de cet épisode particulier, pas la vraie performance moyenne

### La solution

Avec 4 environnements et 256 steps par update :
- 4 environnements avec des seeds différentes → **diversité** des trajectoires
- Les gradients PPO moyennent sur 1024 transitions issues de 4 contextes différents → **variance réduite**
- Même principe que dans le papier PPO original (Schulman 2017) qui utilisait 8 envs

### Ce que ça change en pratique

| | Avant (1 env) | Après (4 envs) |
|---|---|---|
| Transitions/update | ~500 | 1024 |
| Diversité | 1 trajectoire | 4 trajectoires indépendantes |
| Mean100 max observé | ~93 | ~115 |
| Oscillations | larges et lentes | plus rapides, recovery plus vite |

---

## LR Annealing

Le learning rate décroît **linéairement** depuis sa valeur initiale jusqu'à 10% de celle-ci au fil des updates, avec un plancher à 10% pour ne jamais tomber à zéro.

**Pourquoi** : en début d'entraînement la politique est mauvaise, on accepte de grands updates. En fin d'entraînement la politique est bonne, on veut des corrections fines sans détruire ce qui a été appris.

**Le plancher à 10% est important** : une première version testée sans plancher annulait aussi `clip_eps` vers zéro, ce qui bloquait toute mise à jour de la politique et provoquait un effondrement complet (mean=-88.6 observé en test).

---

## Rollout vectorisé — `VecRolloutBuffer`

### Collecte

À chaque step, les observations, actions, récompenses et flags de terminaison des 4 environnements sont stockés simultanément. Les épisodes peuvent se terminer au milieu de la collecte — gymnasium auto-reset l'environnement concerné automatiquement. Le flag `done` coupe le calcul des avantages à ce point pour ne pas mélanger deux épisodes différents.

### GAE par environnement

Le calcul des avantages (GAE) se fait en remontant dans le temps depuis la dernière transition. Quand un épisode se termine dans un environnement, deux choses se passent : le bootstrap sur la valeur future est coupé (l'épisode est fini, il n'y a pas de valeur future), et l'accumulation GAE est réinitialisée pour ne pas polluer l'avantage de l'épisode suivant dans le même environnement.

### Aplatissage

À la fin de la collecte, les données de shape (256 steps, 4 envs) sont aplaties en un seul batch de 1024 transitions, passé directement à `agent.update()`.

---

## Suivi des épisodes

Les épisodes complétés pendant la collecte sont détectés via les flags `terminated` et `truncated`. Ils sont loggés après l'update PPO avec la vraie loss. Pour déterminer la raison de terminaison (`landed`, `crash`, `truncated`, `out_of_view`, `sleep`), on utilise `infos["final_observation"]` — l'observation réelle juste avant le reset automatique de gymnasium, pas l'observation du nouvel épisode.

---

## Checkpoints

- **`_best.pt`** : sauvegardé chaque fois que `mean100` dépasse le meilleur score précédent (après 100 épisodes minimum)
- **`_solved.pt`** : sauvegardé quand `mean100 >= 200` pour la première fois
- **`_ep{N}.pt`** : sauvegardé tous les 200 updates

---

## Lancement

```bash
# Single seed
python ppo/train.py --seed 0

# Multi-seed parallèle (agents indépendants, pas d'envs partagés)
python ppo/train.py --seeds 0 1 2 3
```

Les résultats sont sauvegardés dans `results/ppo/<timestamp>/` pour la traçabilité.
