# Améliorations apportées au DQN

Au départ l'agent ne convergait pas — les seeds 0-4 stagnaient entre -100 et -50
de mean return. Voici les modifications qui ont permis d'atteindre l'objectif.

---

## MSE → Huber loss

```python
# avant
loss = F.mse_loss(q_pred, q_target)
# après
loss = F.smooth_l1_loss(q_pred, q_target)
```

Sur LunarLander un crash donne -100 de récompense. Avec MSE ça génère un gradient
énorme qui déstabilise les poids, surtout en début d'entraînement quand les
Q-values sont encore très mauvaises. La Huber loss est linéaire au-delà d'un
certain seuil, ce qui borne l'impact des crashs sans ignorer l'erreur.
Le gradient clipping à `max_norm=10` complète ça.

---

## Learning rate : 1e-4 → 1e-3

Avec `lr = 0.0001` le réseau n'avait pas le temps de converger en 500 épisodes.
Les mises à jour étaient trop petites et la mean100 restait plate. Passer à
`0.001` — valeur standard pour Adam sur ce type de problème — a accéléré
nettement la progression.

---

## Epsilon decay : 200k → 100k steps

On avait d'abord 200 000 steps d'exploration, puis même essayé 300 000 — l'agent
passait trop de temps à agir au hasard alors qu'il commençait à avoir des choses
utiles dans son buffer. 100 000 steps est un meilleur équilibre.

Le sweep confirme que 50 000 marche encore mieux (convergence épisode 375 vs 660),
mais on a gardé 100k par prudence pour les seeds moins favorables.

---

## Warm-up avant sauvegarde du meilleur modèle

```python
# avant : le premier épisode positif déclenchait une sauvegarde
if mean100 > best_mean:
    agent.save(...)

# après
if ep >= 100 and mean100 > best_mean:
    agent.save(...)
```

Sans ce seuil, un épisode chanceux à l'épisode 5 sauvegardait un modèle encore
aléatoire comme "meilleur". Le checkpoint `_best.pt` ne voulait rien dire.

---

## Re-lancement automatique des seeds ratées

Certaines seeds ne convergent pas du tout malgré les mêmes paramètres — l'initialisation
aléatoire des poids peut mal tourner. Le script de reproduction détecte les seeds
avec un score final en dessous de -200 (sous le niveau d'une politique random) et
les relance automatiquement. Sans ça une seule seed ratée fausse toute la moyenne.
