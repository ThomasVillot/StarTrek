# DQN LunarLander-v3

> Projet Epitech réalisé en groupe de 2 personnes.

Implémentation DQN appliquée à `LunarLander-v3` — un module lunaire doit apprendre
à atterrir sur un pad en utilisant uniquement les récompenses de l'environnement.

---

## Installation

```bash
python -m venv venv
source venv/bin/activate
pip install -r requirements.txt
```

---

## Utilisation

```bash
# Baselines de référence (random + heuristique)
python baseline.py --episodes 200 --seed 0

# Entraîner un agent DQN
python dqn/train.py --config dqn/configs/default.yaml --seed 0

# Évaluer un checkpoint (100 épisodes, greedy)
python dqn/eval.py --checkpoint checkpoints/dqn_seed0_best.pt --episodes 100

# Évaluation multi-seed (5 seeds, mean ± 95% CI)
python dqn/eval.py --multi-seed --episodes 100

# Reproduire tous les plots et CSV sans retrainer
python dqn/scripts/reproduce_experiments.py --skip-train --skip-baseline --skip-ablation

# Reproduire tout from scratch (train + ablations + eval + plots)
python dqn/scripts/reproduce_experiments.py
```

---

## Structure

```
├── baseline.py               # Politiques random et heuristique
├── dqn/
│   ├── train.py              # Boucle d'entraînement DQN
│   ├── eval.py               # Évaluation multi-seed avec 95% CI
│   ├── agent/                # Agent DQN, réseau MLP, replay buffer
│   ├── configs/              # Configs YAML (default + ablations)
│   └── scripts/              # Repro one-click, sweep hyperparamètres
├── shared/
│   ├── agent/network.py      # Architecture MLP partagée
│   ├── env/wrapper.py        # Wrapper Gymnasium + inférence term_reason
│   └── utils/                # Logger, seed, utilitaires communs
├── checkpoints/              # Meilleurs checkpoints par seed
├── results/                  # CSV, plots PNG, ablations
├── videos/                   # Vidéos training et évaluation
└── doc/                      # Rapport et notes
```

---

## Résultats

| Seed | Mean (100 ep) | 95% CI |
|---|---|---|
| 0 | 254.9 | ±10.1 |
| 1 | 243.2 | ±16.3 |
| 2 | 238.8 | ±13.4 |
| 3 | 242.1 | ±14.4 |
| 4 | 238.7 | ±9.2  |
| **ALL** | **243.6** | **±5.8** |

Critère atteint : mean ≥ 200 sur 100 épisodes consécutifs (toutes les seeds).
Écart-type inter-seeds : **2.7%** (< 5%).

---

## Ablations

| Config | Paramètre modifié | Last-100 mean |
|---|---|---|
| default | — | ~243 |
| small_buffer | capacity 50k → 10k | ~162 |
| soft_update | tau 0.001 → 0.005 | ~236 |

---

## Documentation

- [doc/report.md](doc/report.md) — rapport complet
- [doc/ameliorations.md](doc/ameliorations.md) — historique des améliorations
- [dqn/agent/README.md](dqn/agent/README.md) — choix de conception de l'agent
- [dqn/configs/README.md](dqn/configs/README.md) — explication des hyperparamètres
