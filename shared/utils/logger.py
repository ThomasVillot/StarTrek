"""
utils/logger.py
Logger d'entraînement : enregistre les métriques épisode par épisode
dans un CSV et génère des graphes PNG à la fin du run.

Métriques loggées : return, ep_length, term_reason, epsilon, loss
Graphes générés   : returns (+ moyenne glissante), epsilon, loss, terminaisons
"""

import csv
from collections import Counter
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np


class Logger:
    """
    Enregistre les metriques d'entrainement dans un CSV
    et genere les plots associes.
 
    Parametres
    ----------
    log_dir : str
        Dossier de sortie (cree automatiquement si besoin).
    run_name : str
        Nom du run (prefixe des fichiers).
    """
 
    _FIELDNAMES = [
        "episode",
        "return",
        "ep_length",
        "term_reason",
        "epsilon",
        "loss",
    ]

    def __init__(self, log_dir: str = "results", run_name: str = "run"):
        self.log_dir = Path(log_dir)
        self.run_name = run_name
        self.log_dir.mkdir(parents=True, exist_ok=True)
 
        self._csv_path = self.log_dir / f"{run_name}_metrics.csv"
        self._rows: list[dict] = []

        with open(self._csv_path, "w", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._FIELDNAMES)
            writer.writeheader()


    def log_episode(
        self,
        episode: int,
        ep_return: float,
        ep_length: int,
        term_reason: str,
        epsilon: float = 0.0,
        loss: float = float("nan"),
    ) -> None:
        """Enregistre les metriques d'un episode termine."""
        row = {
            "episode": episode,
            "return": round(ep_return, 4),
            "ep_length": ep_length,
            "term_reason": term_reason,
            "epsilon": round(epsilon, 6),
            "loss": round(loss, 6) if not np.isnan(loss) else "",
        }
        self._rows.append(row)

        with open(self._csv_path, "a", newline="") as f:
            writer = csv.DictWriter(f, fieldnames=self._FIELDNAMES)
            writer.writerow(row)


    def plot_returns(self, window: int = 50) -> None:
        """
        Genere le graphe des returns par episode + moyenne glissante.
        Sauvegarde dans log_dir/run_name_returns.png
        """
        if not self._rows:
            return
 
        episodes = [r["episode"] for r in self._rows]
        returns = [r["return"] for r in self._rows]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(episodes, returns, alpha=0.3, color="#5B9BD5", linewidth=0.8,
                label="Return brut")
 
        if len(returns) >= window:
            ma = np.convolve(returns, np.ones(window) / window, mode="valid")
            ax.plot(episodes[window - 1:], ma, color="#E05C2A", linewidth=1.8,
                    label=f"Moyenne glissante ({window} ep)")
 
        ax.axhline(200, color="#2EA04C", linestyle="--", linewidth=1.2,
                   label="Objectif (200)")
        ax.set_xlabel("Episode")
        ax.set_ylabel("Return")
        ax.set_title(f"{self.run_name} — Returns par episode")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.log_dir / f"{self.run_name}_returns.png", dpi=150)
        plt.close(fig)


    def plot_epsilon(self) -> None:
        """Genere le graphe de la decroissance d'epsilon."""
        if not self._rows:
            return
 
        episodes = [r["episode"] for r in self._rows]
        epsilons = [r["epsilon"] for r in self._rows]
 
        fig, ax = plt.subplots(figsize=(8, 3))
        ax.plot(episodes, epsilons, color="#9467BD", linewidth=1.5)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Epsilon")
        ax.set_title(f"{self.run_name} — Decroissance epsilon")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.log_dir / f"{self.run_name}_epsilon.png", dpi=150)
        plt.close(fig)
 

    def plot_loss(self) -> None:
        """Genere le graphe du loss de training."""
        rows_with_loss = [r for r in self._rows if r["loss"] != ""]
        if not rows_with_loss:
            return
 
        episodes = [r["episode"] for r in rows_with_loss]
        losses = [float(r["loss"]) for r in rows_with_loss]
 
        fig, ax = plt.subplots(figsize=(10, 3))
        ax.plot(episodes, losses, color="#D62728", linewidth=0.8, alpha=0.6)
        ax.set_xlabel("Episode")
        ax.set_ylabel("Loss (Huber)")
        ax.set_title(f"{self.run_name} — Loss d'entrainement")
        ax.set_yscale("log")
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.log_dir / f"{self.run_name}_loss.png", dpi=150)
        plt.close(fig)


    def plot_ep_length(self, window: int = 50) -> None:
        """Genere le graphe de la longueur des episodes + moyenne glissante."""
        if not self._rows:
            return

        episodes = [r["episode"] for r in self._rows]
        lengths = [r["ep_length"] for r in self._rows]

        fig, ax = plt.subplots(figsize=(10, 4))
        ax.plot(episodes, lengths, alpha=0.3, color="#1F77B4", linewidth=0.8,
                label="Longueur brute")

        if len(lengths) >= window:
            ma = np.convolve(lengths, np.ones(window) / window, mode="valid")
            ax.plot(episodes[window - 1:], ma, color="#FF7F0E", linewidth=1.8,
                    label=f"Moyenne glissante ({window} ep)")

        ax.set_xlabel("Episode")
        ax.set_ylabel("Nombre de steps")
        ax.set_title(f"{self.run_name} — Longueur des episodes")
        ax.legend(fontsize=9)
        ax.grid(True, alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.log_dir / f"{self.run_name}_ep_length.png", dpi=150)
        plt.close(fig)


    def plot_termination_stats(self) -> None:
        """Genere un bar chart des raisons de terminaison."""
        if not self._rows:
            return
 
        counts = Counter(r["term_reason"] for r in self._rows)
 
        fig, ax = plt.subplots(figsize=(7, 4))
        bars = ax.bar(counts.keys(), counts.values(),
                      color=["#D62728", "#2CA02C", "#FF7F0E", "#1F77B4", "#9467BD"])
        ax.bar_label(bars, padding=3, fontsize=9)
        ax.set_xlabel("Raison de terminaison")
        ax.set_ylabel("Nombre d'episodes")
        ax.set_title(f"{self.run_name} — Stats de terminaison")
        ax.grid(True, axis="y", alpha=0.3)
        fig.tight_layout()
        fig.savefig(self.log_dir / f"{self.run_name}_termination.png", dpi=150)
        plt.close(fig)


    def plot_all(self, window: int = 50) -> None:
        """Genere tous les graphes d'un coup."""
        self.plot_returns(window)
        self.plot_ep_length(window)
        self.plot_epsilon()
        self.plot_loss()
        self.plot_termination_stats()
        print(f"[Logger] Plots sauvegardes dans : {self.log_dir}")


    def last_n_mean(self, n: int = 100) -> float:
        """Retourne le mean return sur les n derniers episodes."""
        if len(self._rows) < n:
            return float("nan")
        return float(np.mean([r["return"] for r in self._rows[-n:]]))


    def summary(self) -> None:
        """Affiche un resume en console."""
        if not self._rows:
            print("[Logger] Aucun episode enregistre.")
            return
        returns = [r["return"] for r in self._rows]
        print(
            f"[Logger] {len(self._rows)} episodes | "
            f"mean={np.mean(returns):.1f} | "
            f"max={np.max(returns):.1f} | "
            f"last100={self.last_n_mean(100):.1f}"
        )
