"""Mapa de colores de la ronda 1 (alfa frente a gamma).

Uso (desde la carpeta principal del repositorio):
    python scripts/grafica_alfa_gamma.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")          # dibuja directamente a archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import pandas as pd

from rlstock.config import RAIZ

carpeta = RAIZ / "results"
figuras = carpeta / "figures"
figuras.mkdir(exist_ok=True)

df = pd.read_csv(carpeta / "barrido_alfa_gamma.csv")
media = df.pivot_table(index="alfa", columns="gamma", values="beneficio_medio", aggfunc="mean")
desv = df.pivot_table(index="alfa", columns="gamma", values="beneficio_medio", aggfunc="std")
n_semillas = df["semilla"].nunique()

fig, ax = plt.subplots(figsize=(7.5, 5))
im = ax.imshow(media.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(media.columns)), [str(g) for g in media.columns])
ax.set_yticks(range(len(media.index)), [str(a) for a in media.index])
ax.set_xlabel("γ (cuánto mira al futuro: más cerca de 1 = más lejos)")
ax.set_ylabel("α (tamaño del pasito)")
ax.set_title(f"Beneficio medio por mes según α y γ\n({n_semillas} semillas, meses de validación; ε fijo)")
for i in range(media.shape[0]):
    for j in range(media.shape[1]):
        v = media.values[i, j]
        ax.text(j, i, f"{v:.0f}\n±{desv.values[i, j]:.0f}", ha="center", va="center",
                color="white" if v < media.values.mean() else "black", fontsize=10)
fig.colorbar(im, ax=ax, label="beneficio medio")
fig.tight_layout()
fig.savefig(figuras / "barrido_alfa_gamma.png", dpi=200)
plt.close(fig)
print("Guardada en results/figures/barrido_alfa_gamma.png")
