"""Dos gráficas resumen para el README (se dibujan solo con los CSV de results/).

  results/figures/resumen_final.png  -> beneficio medio de cada agente en el examen (barras)
  results/figures/escala_meses.png   -> ¿mejora el DQN si se entrena mucho más? (2.000, 6.000 y 50.000 meses)

Uso (desde la carpeta principal del repositorio):
    python scripts/graficas_readme.py
Necesita results/dqn_50000m_evaluacion.csv (sale de: python scripts/entrenar_dqn.py 50000).
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rlstock.config import RAIZ

res = RAIZ / "results"
fig_dir = res / "figures"
fig_dir.mkdir(exist_ok=True)

AZUL, NARANJA, ROJO, VERDE, GRIS, NEGRO = "#1f77b4", "#ff7f0e", "#d62728", "#2ca02c", "#7f7f7f", "#222222"


def por_semilla(nombre):
    """Beneficio medio de cada semilla de entrenamiento (examen)."""
    return pd.read_csv(res / f"{nombre}_evaluacion.csv").groupby("semilla").beneficio.mean()


desv = lambda v: float(np.std(v))      # desviación "de población" (ddof=0), la misma que usa la tabla de resultados


base = pd.read_csv(res / "baselines.csv")
opt = pd.read_csv(res / "base_stock_optimo.csv")
azar = base[base.agente == "azar_125"].beneficio
mano = base[base.agente == "base_stock"].beneficio
optim = opt[opt.agente == "base_stock_optimo_discreto"].beneficio

# ---------------------------------------------------------------- 1) resumen final
filas = [("Azar", azar.mean(), desv(azar), GRIS),
         ("Base-stock\na mano", mano.mean(), desv(mano), VERDE)]
for etiqueta, nombre, color in [("Q-learning\n(tabla)", "q", AZUL), ("DQN\n2.000 meses", "dqn", NARANJA),
                                ("Double DQN\n2.000 meses", "ddqn", "#e8b27a"), ("DQN\n6.000 meses", "dqn_6000m", ROJO), ("DQN\n50.000 meses", "dqn_50000m", "#8c2d2d")]:
    s = por_semilla(nombre)
    filas.append((etiqueta, s.mean(), desv(s), color))
filas.append(("Base-stock\noptimizado", optim.mean(), desv(optim), NEGRO))

fig, ax = plt.subplots(figsize=(11, 4.8))
x = np.arange(len(filas))
ax.bar(x, [f[1] for f in filas], yerr=[f[2] for f in filas], color=[f[3] for f in filas], capsize=4, width=.65)
for i, f in enumerate(filas):
    ax.text(i, f[1] + f[2] + 14, f"{f[1]:.0f}", ha="center", fontsize=11, fontweight="bold")
ax.axhline(optim.mean(), color=NEGRO, ls=":", lw=1.2)
ax.set_xticks(x, [f[0] for f in filas], fontsize=9)
ax.set_ylim(0, 1050)
ax.set_ylabel("beneficio medio por mes (examen)")
ax.set_title("Resultado final: la IA aprende sola y llega al 97 % del experto bien ajustado")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "Barras de error: desviación entre las 5 semillas de entrenamiento (en azar y base-stock, entre los 50 meses de examen). "
         "Examen: meses 1000-1049, ε = 0.", fontsize=7, color=GRIS)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(fig_dir / "resumen_final.png", dpi=200)
plt.close(fig)

# ---------------------------------------------------------------- 2) escala de meses
puntos = [(2000, por_semilla("dqn")), (6000, por_semilla("dqn_6000m")), (50000, por_semilla("dqn_50000m"))]
fig, ax = plt.subplots(figsize=(8, 4.8))
rng = np.random.default_rng(0)
for k, (m, s) in enumerate(puntos):
    xs = np.full(len(s), k) + rng.uniform(-.07, .07, len(s))
    ax.scatter(xs, s.values, color=ROJO, alpha=.55, s=45, zorder=3)
    ax.errorbar(k, s.mean(), yerr=desv(s), color=NEGRO, capsize=7, lw=2, zorder=4, marker="D", ms=7)
    ax.text(k + .12, s.mean(), f"{s.mean():.0f}", va="center", fontweight="bold")
ax.plot(range(3), [s.mean() for _, s in puntos], color=NEGRO, lw=1, alpha=.5, zorder=2)
ax.axhline(optim.mean(), color=NEGRO, ls=":", lw=1.2)
ax.text(2.45, optim.mean() + 3, f"base-stock optimizado ({optim.mean():.0f})", ha="right", fontsize=9)
ax.axhline(mano.mean(), color=VERDE, ls="--", lw=1.2)
ax.text(2.45, mano.mean() + 3, f"base-stock a mano ({mano.mean():.0f})", ha="right", fontsize=9, color=VERDE)
ax.set_xticks(range(3), [f"{m:,} meses".replace(",", ".") for m, _ in puntos])
ax.set_xlim(-.4, 2.5)
ax.set_ylim(800, 930)
ax.set_ylabel("beneficio medio por mes (examen)")
ax.set_title("¿Y si el DQN entrena muchísimo más? Se estanca")
ax.spines[["top", "right"]].set_visible(False)
fig.text(0.01, 0.01, "Cada punto es una semilla; rombo y barra: media ± desviación entre semillas. Con 50.000 meses la exploración también dura más.", fontsize=7, color=GRIS)
fig.tight_layout(rect=(0, 0.03, 1, 1))
fig.savefig(fig_dir / "escala_meses.png", dpi=200)
print("Guardado en results/figures/: resumen_final.png y escala_meses.png")
