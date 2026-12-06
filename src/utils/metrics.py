import csv
import os
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt


class TrainingLogger:
    """Registra métricas de entrenamiento en CSV y genera la curva de aprendizaje."""

    def __init__(self, csv_path: str, plot_path: str, resume: bool = False):
        self.csv_path = csv_path
        self.plot_path = plot_path
        self.episodes = []
        self.rewards = []
        self.bb_per_100 = []

        os.makedirs(os.path.dirname(csv_path), exist_ok=True)
        os.makedirs(os.path.dirname(plot_path), exist_ok=True)

        if resume and os.path.exists(self.csv_path):
            with open(self.csv_path, mode="r", encoding="utf-8") as f:
                reader = csv.DictReader(f)
                for row in reader:
                    self.episodes.append(int(row["episode"]))
                    self.rewards.append(float(row["avg_payoff_vs_random"]))
                    self.bb_per_100.append(float(row["bb_per_100"]))
        else:
            with open(self.csv_path, mode="w", newline="", encoding="utf-8") as f:
                writer = csv.writer(f)
                writer.writerow(["episode", "avg_payoff_vs_random", "bb_per_100"])

    @property
    def last_episode(self) -> int:
        return self.episodes[-1] if self.episodes else 0

    @property
    def best_reward(self) -> float:
        return max(self.rewards) if self.rewards else float("-inf")

    def log(self, episode: int, avg_payoff: float):
        bb100 = avg_payoff * 100.0
        self.episodes.append(episode)
        self.rewards.append(avg_payoff)
        self.bb_per_100.append(bb100)

        with open(self.csv_path, mode="a", newline="", encoding="utf-8") as f:
            writer = csv.writer(f)
            writer.writerow([episode, f"{avg_payoff:.4f}", f"{bb100:.2f}"])

    def plot(self, title: str = "Curva de Aprendizaje NFSP vs Random"):
        if not self.episodes:
            return

        plt.figure(figsize=(10, 5))
        plt.plot(
            self.episodes, self.bb_per_100,
            marker="o", linewidth=1.5, alpha=0.45, color="#1f77b4",
            label="Evaluación puntual (5,000 manos)"
        )

        # Tendencia suavizada (media móvil de 3 puntos)
        if len(self.bb_per_100) >= 3:
            kernel = np.ones(3) / 3
            smooth = np.convolve(self.bb_per_100, kernel, mode="valid")
            plt.plot(
                self.episodes[1:-1], smooth,
                linewidth=2.8, color="#d62728",
                label="Tendencia (media móvil)"
            )

        plt.axhline(0, color="gray", linestyle="--", linewidth=1)
        plt.title(title)
        plt.xlabel("Episodios (Manos de Self-Play)")
        plt.ylabel("Rendimiento (BB / 100 manos)")
        plt.legend()
        plt.grid(True, alpha=0.3)
        plt.tight_layout()
        plt.savefig(self.plot_path, dpi=150)
        plt.close()