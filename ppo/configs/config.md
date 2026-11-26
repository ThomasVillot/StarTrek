# Configuration PPO — Hyperparamètres et justifications

## Fichier : `ppo/configs/ppo_default.yaml`

Les valeurs actuelles sont issues d'un **random search** sur 20 trials × 2 seeds × 800 épisodes (Bergstra & Bengio 2012). Les meilleurs hyperparamètres ont été sélectionnés sur le critère `mean_best_mean` agrégé sur les seeds.

---

## Algorithme (`algo`)

### `lr: 0.00043` — Learning rate Adam

**Espace exploré** : log-uniforme `[1e-4, 1e-3]`

**Pourquoi cette valeur** : trouvée par le sweep. Un LR trop faible (< 1e-4) ralentit la convergence ; trop fort (> 1e-3) cause des updates instables visibles comme des spikes de loss à >20 dans les logs. `4.3e-4` est dans la plage recommandée par la littérature PPO (3e-4 à 5e-4).

**Note** : le LR est ensuite annelé linéairement pendant l'entraînement (voir `training.md`).

---

### `gamma: 0.99` — Facteur d'actualisation

**Fixé manuellement**, non inclus dans le sweep.

**Pourquoi 0.99** : LunarLander est un épisode long (~300-600 steps) avec un reward terminal significatif (+100 pour atterrir, -100 pour crasher). Un gamma élevé est nécessaire pour que l'agent "voie" ce reward terminal depuis les premières actions. Avec `gamma=0.95`, le reward terminal est atténué d'un facteur `0.95^300 ≈ 7e-7` — quasi invisible.

---

### `gae_lambda: 0.862` — Lambda du GAE

**Espace exploré** : uniforme `[0.85, 0.99]`

**Rôle** : contrôle le biais-variance tradeoff dans l'estimation des avantages.
- `λ=1` → TD(∞) = Monte Carlo : pas de biais, forte variance
- `λ=0` → TD(0) : fort biais, faible variance
- `λ=0.862` : légèrement biaisé vers TD(0), réduit la variance des gradients sans trop de biais

**Pourquoi pas 0.95 (valeur classique)** : le sweep a trouvé que `0.862` donnait de meilleures performances sur LunarLander, probablement parce que les épisodes sont assez longs et qu'un lambda plus bas limite l'accumulation d'erreurs d'estimation.

---

### `clip_eps: 0.124` — Epsilon du clipping PPO

**Espace exploré** : uniforme `[0.1, 0.3]`

**Rôle** : limite le ratio `π_new/π_old` dans `[1-ε, 1+ε]`. Un petit epsilon → updates plus conservatifs mais plus stables. Un grand epsilon → updates plus agressifs mais risque de policy collapse.

**Pourquoi pas annealer clip_eps** : une version annealing de clip_eps vers 0 a été testée et a causé un effondrement complet (mean=-88.6) — quand `clip_eps≈0`, aucune mise à jour n'est possible, la politique se fige.

**Valeur 0.124** : légèrement plus petit que le standard 0.2, ce qui correspond à un training plus conservatif — cohérent avec les tendances observées pour LunarLander où les updates trop agressifs causent des oscillations.

---

### `value_coef: 0.5` — Poids de la value loss

**Fixé à la valeur standard**, non inclus dans le sweep.

**Pourquoi 0.5** : avec un backbone partagé, sans ce facteur la value loss dominerait la policy loss (elle est en moyenne plus grande). `0.5` est la valeur recommandée par OpenAI Baselines et stable-baselines3.

---

### `entropy_coef: 0.061` — Poids du bonus d'entropie

**Espace exploré** : uniforme `[0.01, 0.15]`

**Rôle** : pénalise les politiques trop déterministes. Évite que l'agent converge prématurément vers une stratégie sous-optimale (par ex. toujours utiliser le même moteur).

**Pourquoi 0.061** : assez haut pour maintenir une entropie de ~0.9-1.0 (visible dans les logs) sans empêcher la convergence. Une valeur trop basse (< 0.01) amènerait l'entropie vers 0 = politique quasi-déterministe = plus d'exploration = risque de minimum local.

---

### `n_epochs: 8` — Passes sur le rollout

**Espace exploré** : `{4, 8, 12, 16}`

**Rôle** : nombre de fois où le même rollout est réutilisé pour des updates de gradient.

**Compromis** : plus d'epochs = meilleure utilisation des données, mais le ratio `π_new/π_old` s'éloigne de 1 à chaque pass → le clipping perd son sens après un certain nombre de passes. 8 est un compromis courant (PPO paper original utilise 10).

---

### `batch_size: 64` — Taille des mini-batches

**Espace exploré** : `{16, 32, 64}`

Avec 1024 transitions par rollout (4 envs × 256 steps), `batch_size=64` → `1024/64 = 16` mini-batches par epoch → `16 × 8 = 128` updates de gradient par rollout. Un batch trop petit augmente le bruit du gradient ; trop grand réduit la diversité des updates dans une epoch.

---

### `max_grad_norm: 0.5` — Gradient clipping

**Fixé à la valeur standard** de la littérature PPO. Protège contre les spikes de loss qui pourraient faire exploser les poids.

---

### `hidden_size: 128` — Taille des couches cachées

**Fixé manuellement**. LunarLander a un espace d'observation simple (8 dims) et 4 actions — un réseau 128×128 est largement suffisant. Un réseau plus grand n'apporterait pas de bénéfice et ralentirait l'entraînement.

---

### `n_envs: 4` — Environnements parallèles

Ajouté après les sweeps initiaux. Voir `training.md` pour la justification complète. La valeur 4 est un compromis : au-delà de 4-8 envs, les gains marginaux diminuent pour LunarLander sur CPU.

---

## Entraînement (`train`)

### `max_episodes: 3000` — Nombre de policy updates

Avec `n_envs=4` et `steps_per_update=256`, cela représente `3000 × 256 × 4 = 3.07M` transitions totales. Empiriquement suffisant pour converger sur LunarLander (target=200 atteint entre update 1500-2500 selon les seeds).

### `steps_per_update: 256`

Avec 4 envs → 1024 transitions par update. Augmenter ce paramètre donne plus de données par update (moins de variance) mais ralentit la réactivité de la politique aux nouvelles observations.

### `target_score: 200`

Standard LunarLander-v3 : un `mean100 >= 200` est considéré comme "résolu". En pratique le score greedy (eval) est ~15-30% supérieur au mean100 en training.

### `min_ep_for_best: 100`

Évite de sauvegarder un faux "meilleur" checkpoint basé sur peu d'épisodes au début de l'entraînement où la variance est très haute.
