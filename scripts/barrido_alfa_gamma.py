"""Ronda 1 del barrido: alfa (pasito) frente a gamma (cuánto mira al futuro).

La bajada de epsilon se queda FIJA (la de q_learning en base.yaml).
Uso (desde la carpeta principal del repositorio):
    python scripts/barrido_alfa_gamma.py
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from rlstock.config import cargar_config, RAIZ
from rlstock.discretizador import Discretizador
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento import entrenar, PoliticaLibreta
from rlstock.evaluacion import evaluar


def una_prueba(trabajo):
    """Entrena UNA libreta con UN par (alfa, gamma) y UNA semilla, y la evalúa."""
    alfa, gamma, semilla = trabajo
    config = cargar_config()
    hp = config["q_learning"]
    agente, _ = entrenar(config, alfa, gamma, hp["eps_inicial"], hp["eps_final"],
                         hp["decaimiento"], hp["episodios"], semilla)
    env = crear_entorno(config, discreto=True)
    politica = PoliticaLibreta(agente, Discretizador(config["tramos"]))
    # Semillas de VALIDACIÓN (2000...), no las del examen final (1000...)
    r = evaluar(env, politica, config["semillas"]["validacion_inicio"],
                config["semillas"]["episodios_evaluacion"])
    return {"alfa": alfa, "gamma": gamma, "semilla": semilla, "beneficio_medio": r.mean()}


if __name__ == "__main__":
    config = cargar_config()
    barrido = config["barrido_alfa_gamma"]
    trabajos = list(product(barrido["alfa"], barrido["gamma"], barrido["semillas"]))
    print(f"{len(trabajos)} pruebas en total, repartidas entre los hilos del procesador...")

    inicio = time.time()
    with ProcessPoolExecutor(max_workers=barrido["procesos"]) as pool:
        filas = list(pool.map(una_prueba, trabajos))
    print(f"Terminado en {time.time() - inicio:.0f} segundos")

    df = pd.DataFrame(filas)
    df.to_csv(RAIZ / "results" / "barrido_alfa_gamma.csv", index=False)

    print("\nMedia entre semillas (filas: alfa, columnas: gamma):")
    print(df.pivot_table(index="alfa", columns="gamma", values="beneficio_medio",
                         aggfunc="mean").round(0).to_string())
    print("\nDesviación entre semillas (más baja = resultado más fiable):")
    print(df.pivot_table(index="alfa", columns="gamma", values="beneficio_medio",
                         aggfunc="std").round(0).to_string())
