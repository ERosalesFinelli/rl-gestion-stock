"""Dibuja las figuras de la libreta a partir de los resultados guardados en results/.

Uso (desde la carpeta principal del repositorio):
    python scripts/graficas_q.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")          # dibuja directamente a archivo, sin abrir ventanas
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rlstock.config import RAIZ

carpeta = RAIZ / "results"
figuras = carpeta / "figures"
figuras.mkdir(exist_ok=True)

# ---------- 1) Mapa de colores del barrido ----------
barrido = pd.read_csv(carpeta / "barrido_q.csv")
tabla = barrido.pivot_table(index="alfa", columns="decaimiento",
                            values="beneficio_medio", aggfunc="mean")

fig, ax = plt.subplots(figsize=(7, 5))
im = ax.imshow(tabla.values, cmap="viridis", aspect="auto")
ax.set_xticks(range(len(tabla.columns)), [str(c) for c in tabla.columns])
ax.set_yticks(range(len(tabla.index)), [str(a) for a in tabla.index])
ax.set_xlabel("Decaimiento de ε (más cerca de 1 = explora más tiempo)")
ax.set_ylabel("α (tamaño del pasito)")
ax.set_title("Beneficio medio por mes según los ajustes\n(5 semillas, meses de validación)")
for i in range(tabla.shape[0]):
    for j in range(tabla.shape[1]):
        v = tabla.values[i, j]
        ax.text(j, i, f"{v:.0f}", ha="center", va="center",
                color="white" if v < tabla.values.mean() else "black", fontsize=11)
fig.colorbar(im, ax=ax, label="beneficio medio")
fig.tight_layout()
fig.savefig(figuras / "barrido_mapa.png", dpi=200)
plt.close(fig)

# ---------- 2) Curva de aprendizaje ----------
ent = pd.read_csv(carpeta / "q_entrenamiento.csv")
curva = ent.pivot(index="episodio", columns="semilla", values="beneficio")
media = curva.mean(axis=1).rolling(100, min_periods=30).mean()      # suavizada
base = pd.read_csv(carpeta / "baselines.csv").groupby("agente")["beneficio"].mean()

fig, ax = plt.subplots(figsize=(7, 4.5))
ax.plot(media.index, media.values, color="tab:blue", label="Libreta (entrenando, media de 5 semillas)")
ax.axhline(base["base_stock"], color="tab:green", ls="--", label=f"Base-stock ({base['base_stock']:.0f})")
ax.axhline(base["azar_125"], color="tab:gray", ls="--", label=f"Azar con 125 acciones ({base['azar_125']:.0f})")
ax.set_xlabel("Mes de entrenamiento")
ax.set_ylabel("Beneficio del mes (media móvil de 100 meses)")
ax.set_title("Curva de aprendizaje de la libreta")
ax.legend(loc="center right")
fig.tight_layout()
fig.savefig(figuras / "curva_aprendizaje.png", dpi=200)
plt.close(fig)

print("Guardadas en results/figures/: barrido_mapa.png y curva_aprendizaje.png")