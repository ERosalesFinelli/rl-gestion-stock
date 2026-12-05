"""¿Qué hace distinto el DQN respecto al base-stock optimizado? Los dos juegan los mismos meses
(validación) y se comparan stock, pedidos, clientes sin atender y beneficio día a día.

Necesita haber ejecutado antes entrenar_dqn.py (usa results/models/dqn_semilla0.pt) y
optimizar_base_stock.py (usa los niveles S del mejor base-stock con 5 niveles).

Uso (desde la carpeta principal del repositorio):
    python scripts/diagnostico.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

from rlstock.agente_dqn import AgenteDQN
from rlstock.baselines import BaseStockDiscreto
from rlstock.config import cargar_config, RAIZ
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import PoliticaDQN

config = cargar_config()
hp = config["dqn"]
ini = config["semillas"]["validacion_inicio"]
n = config["semillas"]["episodios_evaluacion"]
NODOS = ["tienda", "distribuidor", "fábrica"]


def jugar(env, politica, traducir):
    """Juega n meses y apunta, día a día: stock (3 nodos), pedidos (3 nodos), sin atender y beneficio."""
    stock, pedidos, sin_atender, beneficio, dia = [], [], [], [], []
    for k in range(n):
        obs, _ = env.reset(seed=ini + k)
        fin, d = False, 0
        while not fin:
            accion = politica.actuar(obs)
            stock.append(obs[2:5])
            sin_atender.append(obs[1])
            pedidos.append(traducir(accion))
            obs, r, terminado, truncado, _ = env.step(accion)
            beneficio.append(r)
            dia.append(d)
            d += 1
            fin = terminado or truncado
    return (np.array(stock), np.array(pedidos, dtype=float), np.array(sin_atender),
            np.array(beneficio), np.array(dia))


# --- DQN (semilla 0, ya entrenado) ---
env_d = crear_entorno(config, discreto=True)
agente = AgenteDQN(env_d.observation_space.shape[0], env_d.action_space.n, hp["escala_obs"],
                   hp["gamma"], "cpu", 0, hp["neuronas"], hp["tasa_aprendizaje"], hp["escala_recompensa"])
agente.red.load_state_dict(torch.load(RAIZ / "results" / "models" / "dqn_semilla0.pt"))
dqn = jugar(env_d, PoliticaDQN(agente), lambda a: env_d.action(a))

# --- Base-stock optimizado con los mismos 5 niveles de pedido ---
mejor = pd.read_csv(RAIZ / "results" / "barrido_base_stock.csv")
mejor = mejor[mejor.variante == "discreto"].sort_values("beneficio_validacion").iloc[-1]
S = [int(mejor.S_tienda), int(mejor.S_distribuidor), int(mejor.S_fabrica)]
env_c = crear_entorno(config, discreto=False)
base = jugar(env_c, BaseStockDiscreto(env_c, S, config["acciones"]["niveles"]), lambda a: a)

# --- Tabla resumen ---
filas = []
for nombre, (stock, pedidos, sin_atender, beneficio, dia) in (("DQN", dqn), (f"base-stock S={S}", base)):
    fila = {"agente": nombre, "beneficio_por_mes": beneficio.mean() * 30,
            "clientes_sin_atender_medio": sin_atender.mean()}
    for i, nodo in enumerate(NODOS):
        fila[f"stock_medio_{nodo}"] = stock[:, i].mean()
        fila[f"pedido_medio_{nodo}"] = pedidos[:, i].mean()
    filas.append(fila)
tabla = pd.DataFrame(filas)
tabla.to_csv(RAIZ / "results" / "diagnostico.csv", index=False)
print(tabla.round(1).T.to_string(header=False))

# --- Figura ---
fig, ejes = plt.subplots(1, 3, figsize=(14, 4.2))
x = np.arange(3)
for k, (nombre, datos, color) in enumerate((("DQN", dqn, "tab:orange"), ("base-stock óptimo", base, "tab:blue"))):
    ejes[0].bar(x + 0.2 * (2 * k - 1), datos[0].mean(0), 0.4, label=nombre, color=color)
    ejes[1].bar(x + 0.2 * (2 * k - 1), datos[1].mean(0), 0.4, label=nombre, color=color)
    tramos = [datos[3][(datos[4] >= i) & (datos[4] < i + 5)].mean() for i in range(0, 30, 5)]
    ejes[2].plot([f"{i+1}-{i+5}" for i in range(0, 30, 5)], tramos, marker="o", label=nombre, color=color)
for e, t in zip(ejes, ["Stock medio en cada nodo", "Pedido medio en cada nodo", "Beneficio diario según el día del mes"]):
    e.set_title(t)
    e.legend()
ejes[0].set_xticks(x, NODOS)
ejes[1].set_xticks(x, NODOS)
ejes[2].set_xlabel("días del mes")
fig.tight_layout()
(RAIZ / "results" / "figures").mkdir(exist_ok=True)
fig.savefig(RAIZ / "results" / "figures" / "diagnostico.png", dpi=200)
print("Guardada en results/figures/diagnostico.png")
