"""Figuras y tabla extra que pide la guía para la memoria (a partir de results/).

Genera en results/figures/:
  - curvas_comparadas.png : curvas de aprendizaje de Q-learning y DQN + líneas del azar y del base-stock
  - politica_q.png        : mapa de V(s) y pedido a la tienda que aprendió la libreta
y en results/:
  - eficiencia_muestras.csv : meses de entrenamiento hasta llegar a un umbral de beneficio

Uso (desde la carpeta principal del repositorio):
    python scripts/figuras_memoria.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from rlstock.config import RAIZ, cargar_config

res = RAIZ / "results"
fig_dir = res / "figures"
fig_dir.mkdir(exist_ok=True)

# ---------- 1) Curvas de aprendizaje de los dos métodos y de las referencias ----------
VENTANA = 100
metodos = [("q", "Q-learning (tabla, 3.000 meses)", "tab:blue"),
           ("dqn", "DQN (2.000 meses)", "tab:orange"),
           ("dqn_6000m", "DQN (6.000 meses)", "tab:red")]
base = pd.read_csv(res / "baselines.csv").groupby("agente")["beneficio"].mean()
opt = pd.read_csv(res / "base_stock_optimo.csv")
opt = opt[opt["agente"] == "base_stock_optimo_discreto"]["beneficio"].mean()

fig, ax = plt.subplots(figsize=(7.2, 4.4))
for nombre, etiqueta, color in metodos:
    d = pd.read_csv(res / f"{nombre}_entrenamiento.csv")
    c = d.pivot(index="episodio", columns="semilla", values="beneficio").rolling(VENTANA, min_periods=VENTANA).mean()
    media, sd = c.mean(axis=1), c.std(axis=1)
    ax.plot(media.index, media, color=color, label=etiqueta)
    ax.fill_between(media.index, media - sd, media + sd, color=color, alpha=0.15)
ax.axhline(opt, color="black", ls=":", label=f"Base-stock optimizado ({opt:.0f})")
ax.axhline(base["base_stock"], color="tab:green", ls="--", label=f"Base-stock a mano ({base['base_stock']:.0f})")
ax.axhline(base["azar_125"], color="tab:gray", ls="--", label=f"Azar, 125 acciones ({base['azar_125']:.0f})")
ax.set_ylim(300, 960)
ax.set_xlabel("Mes de entrenamiento (cada mes = 30 días)")
ax.set_ylabel("Beneficio por mes (media móvil de 100 meses)")
ax.set_title("Curvas de aprendizaje (media ± desv. de 5 semillas)")
ax.legend(loc="lower right", fontsize=8)
fig.text(0.01, 0.005, "Beneficio medido durante el entrenamiento, con exploración (ε > 0); el examen final usa ε = 0.",
         fontsize=7, color="gray")
fig.tight_layout(rect=(0, 0.02, 1, 1))
fig.savefig(fig_dir / "curvas_comparadas.png", dpi=200)
plt.close(fig)

# ---------- 2) Eficiencia de muestras ----------
filas = []
for umbral in (700, 750, 800):
    for nombre, etiqueta, _ in metodos:
        d = pd.read_csv(res / f"{nombre}_entrenamiento.csv")
        c = d.pivot(index="episodio", columns="semilla", values="beneficio").rolling(VENTANA, min_periods=VENTANA).mean()
        for s in c.columns:
            ok = c[s][c[s] >= umbral]
            filas.append({"metodo": etiqueta, "umbral": umbral, "semilla": s,
                          "meses_hasta_umbral": int(ok.index[0]) if len(ok) else np.nan})
ef = pd.DataFrame(filas)
ef.to_csv(res / "eficiencia_muestras.csv", index=False)
print(ef.groupby(["umbral", "metodo"])["meses_hasta_umbral"].agg(["mean", "std"]).round(0))

# ---------- 3) Política y V(s) de la libreta ----------
cfg = cargar_config()
niveles = np.array(cfg["entorno"]["niveles"]) if "entorno" in cfg and "niveles" in cfg["entorno"] else np.array([0, 10, 20, 40, 80])
tablas = [np.load(res / "models" / f"q_semilla{s}.npy") for s in range(5)]
forma = (5, 5, 5, 5)
visitada = np.mean([(t != 0).any(axis=1) for t in tablas], axis=0) > 0   # visitada por alguna semilla
V = np.nanmean([np.where((t != 0).any(axis=1), t.max(axis=1), np.nan) for t in tablas], axis=0).reshape(forma)
# pedido a la tienda de la acción voraz (primer nivel de la terna), media sobre semillas
pedido = np.nanmean([np.where((t != 0).any(axis=1),
                              niveles[np.unravel_index(t.argmax(axis=1), (5, 5, 5))[0]], np.nan)
                     for t in tablas], axis=0).reshape(forma)
# promedio sobre fábrica y pedidos en camino (ejes 2 y 3), solo situaciones visitadas
V2 = np.nanmean(V, axis=(2, 3))
P2 = np.nanmean(pedido, axis=(2, 3))
etq_t = ["0", "1-20", "21-60", "61-120", ">120"]
etq_d = ["0", "1-40", "41-100", "101-200", ">200"]

fig, axs = plt.subplots(1, 2, figsize=(7.6, 3.6))
for ax, M, titulo, cmap, lab in [(axs[0], V2, "Valor V(s) = máx Q(s,a)", "viridis", "valor"),
                                (axs[1], P2, "Pedido a la tienda que elige", "magma", "unidades")]:
    im = ax.imshow(M, cmap=cmap, origin="lower", aspect="auto")
    ax.set_xticks(range(5), etq_d, fontsize=7)
    ax.set_yticks(range(5), etq_t, fontsize=7)
    ax.set_xlabel("Stock del distribuidor")
    ax.set_ylabel("Stock de la tienda")
    ax.set_title(titulo, fontsize=9)
    for i in range(5):
        for j in range(5):
            if not np.isnan(M[i, j]):
                ax.text(j, i, f"{M[i, j]:.0f}", ha="center", va="center", fontsize=7, color="white")
    fig.colorbar(im, ax=ax, label=lab, fraction=0.046)
fig.suptitle("Libreta aprendida (media de 5 semillas; casillas vacías = nunca visitadas)", fontsize=9)
fig.tight_layout()
fig.savefig(fig_dir / "politica_q.png", dpi=200)
plt.close(fig)
print("Guardado: curvas_comparadas.png, politica_q.png y eficiencia_muestras.csv")
