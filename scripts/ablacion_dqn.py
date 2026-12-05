"""Prueba de mejoras del DQN, una por una, con 10 semillas cada una (se evalúa en los meses de VALIDACIÓN).

Variantes (se definen en el bloque ablacion_dqn de base.yaml):
  base            el DQN de siempre
  n_pasos_5       retornos a 5 pasos (se suman 5 días reales antes de fiarse de la red) con gamma 0.95
  gamma_099       gamma 0.99 (mira más lejos en el futuro)
  posicion        el parte lleva 5 números extra: stock + pedidos en camino (lo que mira el base-stock)
  entrenar_6000   3 veces más meses de entrenamiento

Uso (desde la carpeta principal del repositorio):
    python scripts/ablacion_dqn.py
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import torch

from rlstock.config import cargar_config, RAIZ
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import entrenar_dqn, PoliticaDQN
from rlstock.evaluacion import evaluar


def una_prueba(trabajo):
    variante, cambios, semilla, episodios_prueba = trabajo
    torch.set_num_threads(1)
    config = cargar_config()
    config["dqn"].update(cambios)                          # aplica los cambios de esta variante
    if episodios_prueba:
        config["dqn"]["episodios"] = episodios_prueba      # solo para comprobar que todo funciona
    agente, _, segundos = entrenar_dqn(config, semilla, "cpu")
    env = crear_entorno(config, discreto=True, con_posicion=config["dqn"].get("posicion", False))
    r = evaluar(env, PoliticaDQN(agente), config["semillas"]["validacion_inicio"],
                config["semillas"]["episodios_evaluacion"])
    return {"variante": variante, "semilla": semilla, "beneficio_medio": r.mean(), "segundos": segundos}


if __name__ == "__main__":
    config = cargar_config()
    ab = config["ablacion_dqn"]
    episodios_prueba = int(sys.argv[1]) if len(sys.argv) > 1 else None
    trabajos = [(v, c or {}, s, episodios_prueba)
                for (v, c), s in product(ab["variantes"].items(), ab["semillas"])]
    print(f"{len(trabajos)} entrenamientos ({len(ab['variantes'])} variantes x {len(ab['semillas'])} semillas)...")

    inicio = time.time()
    with ProcessPoolExecutor(max_workers=ab["procesos"]) as pool:
        filas = list(pool.map(una_prueba, trabajos))
    print(f"Terminado en {time.time() - inicio:.0f} segundos")

    df = pd.DataFrame(filas)
    if not episodios_prueba:
        df.to_csv(RAIZ / "results" / "ablacion_dqn.csv", index=False)
    resumen = df.groupby("variante", sort=False)["beneficio_medio"].agg(["mean", "std", "min", "max"]).round(0)
    print("\nBeneficio medio por mes en validación (entre semillas):")
    print(resumen.to_string())
