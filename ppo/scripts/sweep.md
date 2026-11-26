# Hyperparameter Sweep PPO — Random Search

## Fichier : `ppo/scripts/hyperparameter_sweep_ppo.py`

---

## Pourquoi Random Search plutôt que Grid Search ?

Le grid search teste toutes les combinaisons d'un ensemble discret de valeurs. Pour 6 paramètres avec 3 valeurs chacun : `3^6 = 729` combinaisons. C'est infaisable avec un budget de temps limité.

**Random Search** (Bergstra & Bengio, 2012) tire N configurations aléatoirement dans un espace continu. Avantages :
- **Même budget, espace 2-3× plus large exploré** : on ne gaspille pas de slots sur des valeurs intermédiaires peu importantes
- **Les paramètres peu importants ne "gaspillent" pas de slots** : si `n_epochs` n'a que peu d'effet, le grid search teste quand même toutes ses valeurs ; le random search est insensible à ça
- **Résultats reproductibles** : `--sampling-seed 42` fixe le tirage aléatoire

---

## Espace de recherche

| Paramètre | Distribution | Plage |
|---|---|---|
| `algo.lr` | log-uniforme | `[1e-4, 1e-3]` |
| `algo.entropy_coef` | uniforme | `[0.01, 0.15]` |
| `algo.gae_lambda` | uniforme | `[0.85, 0.99]` |
| `algo.clip_eps` | uniforme | `[0.1, 0.3]` |
| `algo.n_epochs` | choix discret | `{4, 8, 12, 16}` |
| `algo.batch_size` | choix discret | `{16, 32, 64}` |

### Pourquoi log-uniforme pour `lr` ?

Le learning rate varie sur des ordres de grandeur (`1e-4` vs `1e-3` = facteur 10). Une distribution uniforme sur `[1e-4, 1e-3]` concentrerait 90% des tirages dans la zone haute `[9e-4, 1e-3]`. La distribution log-uniforme donne une probabilité égale à chaque ordre de grandeur.

### Pourquoi ces plages ?

- `lr [1e-4, 1e-3]` : plage standard PPO, en dessous de 1e-4 la convergence est trop lente, au-dessus de 1e-3 les updates deviennent instables
- `entropy_coef [0.01, 0.15]` : assez large pour explorer sans prendre des valeurs absurdes (> 0.15 rendrait la politique trop aléatoire)
- `gae_lambda [0.85, 0.99]` : zone haute recommandée par la littérature, en dessous de 0.85 le biais devient trop fort
- `clip_eps [0.1, 0.3]` : zone recommandée par le papier PPO (0.1 = conservatif, 0.3 = agressif)
- `n_epochs {4, 8, 12, 16}` : valeurs raisonnables, au-delà de 16 le ratio π_new/π_old s'éloigne trop de 1
- `batch_size {16, 32, 64}` : pas trop petit (gradient bruité) ni trop grand (peu d'updates par epoch)

---

## Exécution

```bash
# Défaut : 20 trials × 2 seeds × 800 épisodes
python ppo/scripts/hyperparameter_sweep_ppo.py

# Personnalisé
python ppo/scripts/hyperparameter_sweep_ppo.py \
    --trials 30 \
    --episodes 1000 \
    --workers 4 \
    --sampling-seed 7     # autre tirage, résultats différents mais reproductibles
```

Les jobs sont exécutés en parallèle via `multiprocessing.Pool`. Le nombre de workers est automatiquement limité au nombre de cœurs CPU disponibles.

---

## Agrégation des résultats

Chaque configuration est évaluée sur `SEEDS = [0, 1]`. Les résultats par seed sont agrégés :

```
mean_best_mean = moyenne des best_mean sur les seeds
std_best_mean  = écart-type inter-seeds (indicateur de robustesse)
```

**Pourquoi agréger sur plusieurs seeds ?** Un bon hyperparamètre doit bien fonctionner quelle que soit la seed aléatoire. Une config qui donne 250 sur seed 0 mais -50 sur seed 1 est moins fiable qu'une config qui donne 180 sur les deux seeds.

---

## Outputs

```
results/ppo/sweep_ppo_random/
├── checkpoints/               ← checkpoints de chaque trial
├── sweep_ppo_random.png       ← bar chart trié par mean_best_mean
└── sweep_ppo_random_results.csv
```

### Format CSV

| Colonne | Description |
|---|---|
| `trial_id` | Identifiant de la configuration (T00 à T19) |
| `mean_best_mean` | Score moyen sur les seeds (critère de sélection) |
| `std_best_mean` | Écart-type inter-seeds (robustesse) |
| `mean_final_mean` | Score moyen à la fin de l'entraînement |
| `lr`, `entropy_coef`, ... | Valeurs des hyperparamètres testés |

---

## Résultats obtenus

Le sweep a duré ~1h30 sur CPU (20 trials × 2 seeds × 800 épisodes en parallèle).

**Meilleure configuration trouvée** (utilisée dans `ppo_default.yaml`) :
```
lr=0.00043  entropy_coef=0.061  gae_lambda=0.862
clip_eps=0.124  n_epochs=8  batch_size=64
```

---

## Limites du sweep actuel

- **2 seeds seulement** : pour une fiabilité statistique correcte il faudrait 5+ seeds, mais le coût en temps devient prohibitif
- **800 épisodes** : moins que le vrai entraînement (3000 updates). Un config qui converge vite peut ne pas être la meilleure sur le long terme
- **Paramètres fixes** : `gamma`, `value_coef`, `hidden_size`, `n_envs` ne sont pas dans l'espace de recherche

## Améliorations possibles

- **Bayesian Optimization** (ex: Optuna) : utilise les résultats précédents pour guider les prochains tirages vers les zones prometteuses
- **Population Based Training** : entraîne une population d'agents et fait évoluer leurs hyperparamètres en cours de route
- Ajouter `n_envs` et `steps_per_update` à l'espace de recherche
