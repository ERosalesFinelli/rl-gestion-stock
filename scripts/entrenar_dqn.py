"""Entrena el DQN con varias semillas, lo evalúa (sin explorar) y guarda los resultados.

Las semillas se reparten en procesos distintos de la CPU, así que tardan lo mismo que una sola.

Uso (desde la carpeta principal del repositorio):
    python scripts/entrenar_dqn.py          # DQN normal   -> results/dqn_*.csv, models/dqn_semilla*.pt
    python scripts/entrenar_dqn.py doble    # Double DQN   -> results/ddqn_*.csv, models/ddqn_semilla*.pt
    python scripts/entrenar_dqn.py 6000     # DQN con 6000 meses -> results/dqn_6000m_*.csv, models/dqn_6000m_semilla*.pt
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


def una_semilla(semilla, episodios, doble, nombre):
    """Entrena una semilla, la evalúa en los meses de examen y guarda la red."""
    torch.set_num_threads(1)          # cada proceso usa un solo hilo para no pisarse
    config = cargar_config()
    ini = config["semillas"]["evaluacion_inicio"]
    n = config["semillas"]["episodios_evaluacion"]
    agente, historial, segundos = entrenar_dqn(config, semilla, "cpu", episodios, doble)
    env = crear_entorno(config, discreto=True)
    r = evaluar(env, PoliticaDQN(agente), ini, n)       # ε = 0 y sin aprender
    torch.save(agente.red.state_dict(), RAIZ / "results" / "models" / f"{nombre}_semilla{semilla}.pt")
    return semilla, r, historial, segundos


if __name__ == "__main__":            # imprescindible en Windows con procesos
    config = cargar_config()
    ini = config["semillas"]["evaluacion_inicio"]
    doble = "doble" in sys.argv[1:]
    nombre = "ddqn" if doble else "dqn"
    numeros = [a for a in sys.argv[1:] if a.isdigit()]
    episodios = int(numeros[0]) if numeros else None      # solo para pruebas rápidas
    if episodios:
        nombre += f"_{episodios}m"                          # no pisa los resultados con los meses del YAML
    print("Método:", "Double DQN" if doble else "DQN normal", f"({episodios or config['dqn']['episodios']} meses)")
    (RAIZ / "results" / "models").mkdir(parents=True, exist_ok=True)

    semillas = config["semillas"]["entrenamiento"]
    with ProcessPoolExecutor(max_workers=len(semillas)) as pool:
        resultados = list(pool.map(una_semilla, semillas, [episodios] * len(semillas),
                                  [doble] * len(semillas), [nombre] * len(semillas)))

    evaluaciones, entrenamientos, medias = [], [], []
    for semilla, r, historial, segundos in resultados:
        medias.append(r.mean())
        print(f"semilla {semilla}: media {r.mean():,.0f}  desviación {r.std():,.0f}  ({segundos:.0f} s)")
        for k, b in enumerate(r):
            evaluaciones.append({"semilla": semilla, "episodio_eval": ini + k, "beneficio": b})
        for ep, b in enumerate(historial):
            entrenamientos.append({"semilla": semilla, "episodio": ep, "beneficio": b})

    print(f"\nENTRE SEMILLAS: media {np.mean(medias):,.0f}  desviación {np.std(medias):,.0f}")
    pd.DataFrame(evaluaciones).to_csv(RAIZ / "results" / f"{nombre}_evaluacion.csv", index=False)
    pd.DataFrame(entrenamientos).to_csv(RAIZ / "results" / f"{nombre}_entrenamiento.csv", index=False)
    print(f"Guardado en results/ ({nombre}_evaluacion.csv, {nombre}_entrenamiento.csv y models/{nombre}_semilla*.pt)")
