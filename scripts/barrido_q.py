"""Barrido de hiperparámetros de la libreta: prueba muchas combinaciones a la vez.

Uso (desde la carpeta principal del repositorio):
    python scripts/barrido_q.py
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd

from rlstock.config import cargar_config, RAIZ
from rlstock.discretizador import Discretizador
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento import entrenar, PoliticaLibreta
from rlstock.evaluacion import evaluar


def una_prueba(trabajo):
    """Entrena UNA libreta con UNA combinación y UNA semilla, y la evalúa."""
    alfa, decaimiento, semilla = trabajo
    config = cargar_config()
    hp = config["q_learning"]
    agente, _ = entrenar(config, alfa, hp["gamma"], hp["eps_inicial"], hp["eps_final"],
                         decaimiento, hp["episodios"], semilla)
    env = crear_entorno(config, discreto=True)
    politica = PoliticaLibreta(agente, Discretizador(config["tramos"]))
    # Se evalúa con semillas de VALIDACIÓN (2000...), no con las del examen final (1000...)
    r = evaluar(env, politica, config["semillas"]["validacion_inicio"],
                config["semillas"]["episodios_evaluacion"])
    return {"alfa": alfa, "decaimiento": decaimiento, "semilla": semilla, "beneficio_medio": r.mean()}


if __name__ == "__main__":
    config = cargar_config()
    barrido = config["barrido_q"]
    trabajos = list(product(barrido["alfa"], barrido["decaimiento"],
                            config["semillas"]["entrenamiento"]))
    print(f"{len(trabajos)} pruebas en total, repartidas entre los hilos del procesador...")

    inicio = time.time()
    with ProcessPoolExecutor(max_workers=barrido["procesos"]) as pool:
        filas = list(pool.map(una_prueba, trabajos))
    print(f"Terminado en {time.time() - inicio:.0f} segundos")

    df = pd.DataFrame(filas)
    df.to_csv(RAIZ / "results" / "barrido_q.csv", index=False)

    resumen = (df.groupby(["alfa", "decaimiento"])["beneficio_medio"]
                 .agg(["mean", "std"]).round(0).reset_index())
    print("\nResultados (media y desviación entre semillas), de mejor a peor:")
    print(resumen.sort_values("mean", ascending=False).to_string(index=False))