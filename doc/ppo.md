# Agent PPO (Proximal Policy Optimization)

## Contexte

PPO est un algorithme on-policy de la famille Actor-Critic. Il apprend directement
une politique (l'actor) et une estimation de la valeur d'un état (le critic),
contrairement au DQN qui apprend une valeur Q par action.

---

## Architecture réseau

Les deux têtes partagent un même backbone MLP (`ActorCritic` dans `agent/network.py`) :

- **backbone** : obs_dim → hidden → hidden (ReLU)
- **policy_head** : hidden → n_actions (logits)
- **value_head** : hidden → 1 (estimation de V(s))

Le backbone partagé permet de réutiliser les mêmes représentations pour les deux
estimations, ce qui réduit le nombre de paramètres.

---

## Clipped Surrogate Objective

Le problème des algorithmes de policy gradient classiques est qu'une mise à jour trop
grande peut détruire la politique en une seule étape.

PPO règle ça en calculant le ratio entre la nouvelle politique et l'ancienne, puis en
le contraignant dans un intervalle `[1-ε, 1+ε]`. Avec `clip_eps = 0.2`, la politique
ne peut pas s'éloigner de plus de 20% de ce qu'elle était avant la mise à jour.

---

## GAE (Generalized Advantage Estimation)

L'avantage mesure si une action était meilleure ou moins bonne que ce qu'on attendait.
GAE calcule cet avantage en faisant un compromis entre deux extrêmes :

- estimation courte (faible variance, fort biais)
- estimation longue sur tout l'épisode (faible biais, forte variance)

Le paramètre `gae_lambda = 0.95` contrôle ce compromis. Le calcul se fait en remontant
l'épisode à l'envers dans `RolloutBuffer.compute_gae()`.

---

## Loss totale

Trois termes combinés :

- **policy loss** : maximiser les actions avantageuses (clippé)
- **value loss** : réduire l'erreur d'estimation de V(s)
- **entropie** : bonus pour maintenir l'exploration et éviter que la politique
  devienne trop certaine trop vite

---

## Hyperparamètres (`configs/ppo_default.yaml`)

| Paramètre | Valeur | Rôle |
|---|---|---|
| `lr` | 0.0003 | Learning rate Adam |
| `gamma` | 0.99 | Facteur d'actualisation |
| `gae_lambda` | 0.95 | Compromis biais-variance du GAE |
| `clip_eps` | 0.2 | Limite du ratio nouvelle/ancienne politique |
| `value_coef` | 0.5 | Poids de la value loss |
| `entropy_coef` | 0.05 | Poids du bonus d'entropie |
| `n_epochs` | 4 | Passes d'optimisation par rollout |
| `batch_size` | 64 | Taille des minibatches |
| `max_grad_norm` | 0.5 | Gradient clipping |

---

## Fichiers

| Fichier | Rôle |
|---|---|
| `agent/network.py` | + classe `ActorCritic` (backbone partagé + 2 têtes) |
| `agent/rollout.py` | Buffer on-policy + calcul GAE |
| `agent/ppo.py` | Agent PPO (select_action, update, save/load) |
| `train_ppo.py` | Boucle d'entraînement |
| `configs/ppo_default.yaml` | Hyperparamètres PPO |
