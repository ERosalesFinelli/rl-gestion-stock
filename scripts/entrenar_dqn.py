"""Entrena el DQN con varias semillas, lo evalúa (sin explorar) y guarda los resultados.

Las semillas se reparten en procesos distintos de la CPU, así que tardan lo mismo que una sola.

Uso (desde la carpeta principal del repositorio):
    python scripts/entrenar_dqn.py
"""
import sys
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from rlstock.config import cargar_config, RAIZ
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import entrenar_dqn, PoliticaDQN
from rlstock.evaluacion import evaluar


def una_semilla(semilla, episodios=None):
    """Entrena una semilla, la evalúa en los meses de examen y guarda la red."""
    torch.set_num_threads(1)          # cada proceso usa un solo hilo para no pisarse
    config = cargar_config()
    ini = config["semillas"]["evaluacion_inicio"]
    n = config["semillas"]["episodios_evaluacion"]
    agente, historial, segundos = entrenar_dqn(config, semilla, "cpu", episodios)
    env = crear_entorno(config, discreto=True)
    r = evaluar(env, PoliticaDQN(agente), ini, n)       # ε = 0 y sin aprender
    torch.save(agente.red.state_dict(), RAIZ / "results" / "models" / f"dqn_semilla{semilla}.pt")
    return semilla, r, historial, segundos


if __name__ == "__main__":            # imprescindible en Windows con procesos
    config = cargar_config()
    ini = config["semillas"]["evaluacion_inicio"]
    episodios = int(sys.argv[1]) if len(sys.argv) > 1 else None
    (RAIZ / "results" / "models").mkdir(parents=True, exist_ok=True)

    semillas = config["semillas"]["entrenamiento"]
    with ProcessPoolExecutor(max_workers=len(semillas)) as pool:
        resultados = list(pool.map(una_semilla, semillas, [episodios] * len(semillas)))

    evaluaciones, entrenamientos, medias = [], [], []
    for semilla, r, historial, segundos in resultados:
        medias.append(r.mean())
        print(f"semilla {semilla}: media {r.mean():,.0f}  desviación {r.std():,.0f}  ({segundos:.0f} s)")
        for k, b in enumerate(r):
            evaluaciones.append({"semilla": semilla, "episodio_eval": ini + k, "beneficio": b})
        for ep, b in enumerate(historial):
            entrenamientos.append({"semilla": semilla, "episodio": ep, "beneficio": b})

    print(f"\nENTRE SEMILLAS: media {np.mean(medias):,.0f}  desviación {np.std(medias):,.0f}")
    pd.DataFrame(evaluaciones).to_csv(RAIZ / "results" / "dqn_evaluacion.csv", index=False)
    pd.DataFrame(entrenamientos).to_csv(RAIZ / "results" / "dqn_entrenamiento.csv", index=False)
    print("Guardado en results/ (dqn_evaluacion.csv, dqn_entrenamiento.csv y models/dqn_semilla*.pt)")
