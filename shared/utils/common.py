"""
utils/common.py
Utilitaires partagés entre tous les scripts du projet.

  set_seed  : fixe toutes les sources d'aléatoire pour la reproductibilité
  load_config : charge un fichier YAML avec des messages d'erreur clairs
"""

import random

import numpy as np
import torch
import yaml


def set_seed(seed: int) -> None:
    """
    Fixe la seed de tous les générateurs aléatoires utilisés dans le projet.

    Couvre : Python random, NumPy, PyTorch CPU et GPU.
    À appeler au tout début d'un run (avant toute création de tenseur
    ou d'environnement) pour garantir la reproductibilité.
    """
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_config(path: str) -> dict:
    """
    Charge un fichier de configuration YAML et retourne un dict Python.

    Lève des erreurs explicites si le fichier est introuvable ou malformé,
    plutôt que de laisser propager des exceptions génériques.

    Paramètres
    ----------
    path : chemin vers le fichier .yaml

    Retourne
    --------
    dict contenant la configuration

    Lève
    ----
    FileNotFoundError si le fichier n'existe pas
    ValueError        si le YAML est invalide
    """
    try:
        with open(path) as f:
            return yaml.safe_load(f)
    except FileNotFoundError:
        raise FileNotFoundError(f"Config introuvable : '{path}'")
    except yaml.YAMLError as e:
        raise ValueError(f"Erreur de parsing YAML dans '{path}' : {e}")
