"""Barrido del DQN: tasa de aprendizaje frente a cada cuántos días se renueva la red objetivo.

Todo lo demás se queda FIJO (bloque dqn de base.yaml). Se evalúa en los meses de VALIDACIÓN (2000...),
no en los del examen final (1000...).
Uso (desde la carpeta principal del repositorio):
    python scripts/barrido_dqn.py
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
    """Entrena UNA red con UN par (tasa de aprendizaje, pasos entre copias) y UNA semilla."""
    torch.set_num_threads(1)
    tasa, copias, semilla = trabajo
    config = cargar_config()
    config["dqn"]["tasa_aprendizaje"] = tasa
    config["dqn"]["pasos_entre_copias"] = copias
    agente, _, _ = entrenar_dqn(config, semilla, "cpu")
    env = crear_entorno(config, discreto=True)
    r = evaluar(env, PoliticaDQN(agente), config["semillas"]["validacion_inicio"],
                config["semillas"]["episodios_evaluacion"])
    return {"tasa_aprendizaje": tasa, "pasos_entre_copias": copias, "semilla": semilla,
            "beneficio_medio": r.mean()}


if __name__ == "__main__":
    config = cargar_config()
    barrido = config["barrido_dqn"]
    trabajos = list(product(barrido["tasa_aprendizaje"], barrido["pasos_entre_copias"],
                            barrido["semillas"]))
    print(f"{len(trabajos)} entrenamientos en total, repartidos entre los hilos del procesador...")

    inicio = time.time()
    with ProcessPoolExecutor(max_workers=barrido["procesos"]) as pool:
        filas = list(pool.map(una_prueba, trabajos))
    print(f"Terminado en {time.time() - inicio:.0f} segundos")

    df = pd.DataFrame(filas)
    df.to_csv(RAIZ / "results" / "barrido_dqn.csv", index=False)

    print("\nMedia entre semillas (filas: tasa de aprendizaje, columnas: pasos entre copias):")
    print(df.pivot_table(index="tasa_aprendizaje", columns="pasos_entre_copias",
                         values="beneficio_medio", aggfunc="mean").round(0).to_string())
    print("\nDesviación entre semillas (más baja = resultado más fiable):")
    print(df.pivot_table(index="tasa_aprendizaje", columns="pasos_entre_copias",
                         values="beneficio_medio", aggfunc="std").round(0).to_string())
