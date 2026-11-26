# Agent DQN — Pourquoi ces choix ?

---

## Pourquoi DQN ?

L'observation est un vecteur de 8 valeurs continues et les actions sont discrètes.
DQN apprend directement sur ce vecteur sans qu'on ait à discrétiser l'espace d'états.
C'est l'algorithme le plus direct pour ce type de problème.

---

## Le double réseau

C'est le point central. Avec un seul réseau, quand on met à jour les poids pour
réduire l'erreur, les cibles bougent aussi — le réseau court après lui-même.
En pratique ça diverge.

On garde donc deux copies : `online_net` apprend, `target_net` reste fixe et sert
de référence stable. `target_net` suit lentement `online_net` via le soft update
(tau = 0.001). On a testé des valeurs plus élevées de tau — au-dessus de 0.005
l'entraînement commence à osciller.

---

## Experience Replay

Sans buffer, le réseau apprendrait sur les transitions dans l'ordre où elles
arrivent. Le problème : chaque état dépend du précédent, donc les transitions
d'un même épisode sont très similaires. On surapprendrait les patterns locaux.

En stockant les expériences et en tirant au hasard dans le buffer, on mélange
des transitions de contextes très différents — l'apprentissage est plus stable.

---

## Exploration

On commence à explorer à 100% (epsilon = 1.0) et on descend linéairement.
Le réglage de la vitesse de descente a été l'un des paramètres les plus difficiles
à calibrer — voir `configs/README.md` pour les détails.

---

## Huber loss plutôt que MSE

Un crash sur LunarLander donne -100 de récompense. Avec MSE, l'erreur au carré
génère un gradient énorme qui perturbe les poids. La Huber loss traite les grandes
erreurs de façon linéaire, ce qui rend le début de l'entraînement beaucoup moins
chaotique.

---

## Pourquoi un MLP ?

L'observation est un vecteur de 8 nombres — pas une image, pas une séquence.
Un CNN n'apporterait rien (pas de structure spatiale), un RNN non plus (pas de
dépendance temporelle longue à capturer). Deux couches de 128 neurones suffisent.
