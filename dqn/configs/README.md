# Configs — Pourquoi ces valeurs ?

Ce dossier contient les fichiers de configuration de chaque expérience.
Ce document explique les choix derrière les paramètres, pas leur définition.

---

## Structure des fichiers

- `default.yaml` — configuration de référence, la baseline DQN
- `ablation_small_buffer.yaml` — même chose mais avec un buffer réduit
- `ablation_soft_update.yaml` — même chose mais avec un tau plus élevé

Les 5 seeds (0 à 4) sont lancées via le script de reproduction :
```bash
python scripts/reproduce_experiments.py
# ou manuellement :
python train.py --config configs/default.yaml --seed 1
```

---

## Les paramètres qui comptent vraiment

### `epsilon_decay: 0.995`

Facteur multiplicatif appliqué à epsilon après chaque épisode : `epsilon = epsilon * 0.995`.
Avec 800 épisodes, epsilon passe de 1.0 à ~0.02 en fin de training — l'exploration
diminue progressivement et l'agent exploite de plus en plus ce qu'il a appris.
Un decay trop rapide (ex: 0.98) coupe l'exploration trop tôt, trop lent et l'agent
n'exploite jamais vraiment sa politique.

### `tau: 0.001`

La valeur la plus sensible. Au-dessus de 0.01 l'entraînement devient
instable sur ce problème — le réseau cible bouge trop vite et les cibles
de la loss changent avant que l'agent ait eu le temps de s'y adapter.
On a testé 0.005 dans l'ablation, les résultats sont en `results/ablation_soft_update/`.

### `buffer capacity: 50_000`

On stocke les 50 000 dernières expériences. En dessous de 10 000 (ablation),
l'agent revoit trop souvent les mêmes situations récentes et apprend mal
les comportements rares comme atterrir proprement sans crash.

### `gamma: 0.99`

L'agent pense loin dans le futur. C'est important ici car la récompense
principale (+100) arrive seulement à l'atterrissage — si gamma était bas,
l'agent l'ignorerait et optimiserait uniquement les petites récompenses immédiates.

### `min_size: 1_000`

On attend d'avoir 1000 expériences avant de commencer à apprendre.
Si on commence trop tôt, les premiers batchs contiennent presque tous
des actions aléatoires et le réseau apprend des choses inutiles.

---

## Les ablations

### Pourquoi tester le buffer réduit ?

Un petit buffer signifie que l'agent apprend principalement sur ses
expériences récentes. Si l'agent traverse une mauvaise phase, il va
surappendre dessus. On voulait voir si la taille du buffer changeait vraiment quelque chose
ou si c'était un paramètre secondaire.

### Pourquoi tester un tau plus élevé ?

Avec `tau = 0.001` le réseau cible met très longtemps à suivre le
réseau qui apprend. L'idée derrière l'ablation à `tau = 0.005` était
de voir si un transfert plus rapide accélère l'apprentissage ou au
contraire le fait diverger.
