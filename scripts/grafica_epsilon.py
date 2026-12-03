"""Gráfico de la ronda 2 del barrido (ritmo de bajada de epsilon).

Uso (desde la carpeta principal del repositorio):
    python scripts/grafica_epsilon.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")          # dibuja directamente a archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import pandas as pd

from rlstock.config import cargar_config, RAIZ

config = cargar_config()
episodios = config["q_learning"]["episodios"]
carpeta = RAIZ / "results"
figuras = carpeta / "figures"
figuras.mkdir(exist_ok=True)

df = pd.read_csv(carpeta / "barrido_epsilon.csv")
g = df.groupby("mes_minimo")["beneficio_medio"].agg(["mean", "std"])
b = config["barrido_epsilon"]

fig, ax = plt.subplots(figsize=(7, 4))
ax.errorbar(range(len(g)), g["mean"], yerr=g["std"], fmt="o-", capsize=5, color="tab:blue")
ax.set_xticks(range(len(g)), [f"{m}\n({100 * m // episodios} %)" for m in g.index])
ax.set_xlabel("Mes en que ε llega a su mínimo (y % del entrenamiento)")
ax.set_ylabel("Beneficio medio por mes (validación)")
ax.set_title(f"Ronda 2: ritmo de bajada de ε  (α={b['alfa']}; γ={b['gamma']}; "
             f"{df['semilla'].nunique()} semillas)\nlas barras son la desviación entre semillas")
for i, (m, s) in enumerate(zip(g["mean"], g["std"])):
    ax.text(i + 0.08, m + s + 4, f"{m:.0f}", ha="left", fontsize=10)
ax.set_ylim(g["mean"].min() - g["std"].max() - 20, g["mean"].max() + g["std"].max() + 40)
fig.tight_layout()
fig.savefig(figuras / "barrido_epsilon.png", dpi=200)
plt.close(fig)
print("Guardada en results/figures/barrido_epsilon.png")
