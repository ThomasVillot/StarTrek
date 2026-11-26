# Agent PPO — Architecture et fonctionnement

## Vue d'ensemble

L'agent implémente **PPO-Clip** (Proximal Policy Optimization, Schulman et al. 2017) avec une architecture Actor-Critic à backbone partagé.

---

## Réseau de neurones — `ActorCritic`

Le réseau est composé de trois parties :

- **Backbone partagé** : deux couches denses de 128 neurones avec activation ReLU. Il reçoit les 8 valeurs d'observation et produit une représentation interne commune aux deux têtes. Le partager force le réseau à construire une représentation utile à la fois pour décider quoi faire et pour évaluer la situation.

- **Policy head (Actor)** : une couche linéaire qui produit 4 scores (un par action). Ces scores sont convertis en probabilités, depuis lesquelles une action est tirée aléatoirement. Les 4 actions disponibles sont : ne rien faire, moteur gauche, moteur principal, moteur droit.

- **Value head (Critic)** : une couche linéaire qui produit un seul scalaire, V(s). C'est l'estimation de la récompense future totale depuis l'état courant. Il ne choisit jamais l'action — il sert uniquement à calculer les avantages GAE.

---

## Sélection d'action

**En entraînement**, l'agent tire aléatoirement une action selon les probabilités de la distribution. Contrairement au DQN, il n'y a pas d'epsilon — l'exploration vient naturellement de la distribution stochastique. Plus l'entropie est haute, plus la politique est aléatoire et exploratrice.

**En évaluation**, l'agent prend directement l'action avec le score le plus élevé (greedy). C'est pourquoi le score en évaluation (246.0) est toujours supérieur au mean100 mesuré en entraînement (113.2).

En entraînement avec 4 environnements parallèles, la sélection d'action se fait en batch : les observations des 4 environnements sont envoyées en une seule fois au réseau, qui retourne 4 actions simultanément.

---

## Mise à jour PPO

### Objectif clippé — la contribution centrale de PPO

À chaque mise à jour, PPO compare la nouvelle politique à l'ancienne via un ratio de probabilité. Si ce ratio s'éloigne trop de 1 (c'est-à-dire que la nouvelle politique diverge trop de l'ancienne), la mise à jour est écrêtée. Cela empêche un seul gradient trop grand de détruire la politique — ce phénomène, appelé "policy collapse", causait des effondrements dans les versions antérieures sans clipping.

### Loss totale

La loss que l'agent minimise combine trois termes :

- **Policy loss** : encourage les actions qui ont obtenu de bons avantages, dans la limite du clipping.
- **Value loss** : force le Critic à mieux estimer V(s) en minimisant l'erreur entre sa prédiction et le return réellement observé.
- **Bonus d'entropie** : pénalise les politiques trop déterministes pour maintenir l'exploration. Sans ce terme, l'agent convergerait trop vite vers une stratégie sous-optimale.

### Normalisation des avantages

Avant chaque mise à jour, les avantages sont normalisés (moyenne 0, écart-type 1). Cela stabilise la magnitude des gradients quelle que soit l'échelle absolue des récompenses.

### Réutilisation du rollout

Chaque rollout collecté est réutilisé 8 fois avec des mini-batches aléatoires. Contrairement au DQN qui peut réutiliser ses données indéfiniment depuis un replay buffer, PPO ne peut pas les réutiliser trop longtemps — au-delà d'un certain nombre de passes, la politique a tellement changé que les données collectées par l'ancienne politique ne sont plus représentatives.

---

## Gradient clipping

La norme du gradient est plafonnée à 0.5 avant chaque mise à jour. Cela protège contre les spikes de loss (observés jusqu'à 25 dans les logs) qui pourraient faire exploser les poids du réseau.

---

## Sauvegarde / chargement

Le checkpoint sauvegarde le réseau, l'état de l'optimiseur, et les dimensions d'entrée/sortie. L'optimiseur est inclus car Adam maintient des moments internes par paramètre — sans eux, reprendre l'entraînement depuis un checkpoint repartirait avec un comportement différent.
