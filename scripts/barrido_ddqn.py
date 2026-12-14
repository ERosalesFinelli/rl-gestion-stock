"""Barrido del DOUBLE DQN: tasa de aprendizaje frente a cada cuántos días se renueva la red objetivo.

Es el mismo barrido que el del DQN (scripts/barrido_dqn.py), pero con doble=True, para que cada método tenga sus propios ajustes.

Todo lo demás se queda FIJO (bloque dqn de base.yaml). Se evalúa en los meses de VALIDACIÓN (2000...),
no en los del examen final (1000...).
Uso (desde la carpeta principal del repositorio):
    python scripts/barrido_ddqn.py            # barrido completo -> results/barrido_ddqn.csv
    python scripts/barrido_ddqn.py prueba     # comprobación rápida (2 entrenamientos cortos, no guarda nada)
Mientras corre, va escribiendo cuántos entrenamientos lleva y cuánto falta (estimado).
Con Ctrl+C se para sin guardar nada.
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor, as_completed
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd
import torch

from rlstock.config import cargar_config, RAIZ
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import entrenar_dqn, PoliticaDQN
from rlstock.evaluacion import evaluar


EPISODIOS_PRUEBA = None


def una_prueba(trabajo):
    """Entrena UNA red con UN par (tasa de aprendizaje, pasos entre copias) y UNA semilla."""
    torch.set_num_threads(1)
    tasa, copias, semilla = trabajo
    config = cargar_config()
    config["dqn"]["tasa_aprendizaje"] = tasa
    config["dqn"]["pasos_entre_copias"] = copias
    agente, _, _ = entrenar_dqn(config, semilla, "cpu", EPISODIOS_PRUEBA, True)   # True = Double DQN
    env = crear_entorno(config, discreto=True)
    r = evaluar(env, PoliticaDQN(agente), config["semillas"]["validacion_inicio"],
                config["semillas"]["episodios_evaluacion"])
    return {"tasa_aprendizaje": tasa, "pasos_entre_copias": copias, "semilla": semilla,
            "beneficio_medio": r.mean()}


if __name__ == "__main__":
    config = cargar_config()
    # Si base.yaml no tiene el bloque "barrido_ddqn", se usa esta rejilla (la misma que la del DQN sin 0.01):
    # 4 tasas x 5 copias x 10 semillas = 200 entrenamientos.
    barrido = config.get("barrido_ddqn") or {
        "tasa_aprendizaje": [0.0001, 0.0003, 0.001, 0.003],
        "pasos_entre_copias": [100, 250, 500, 1000, 2000],
        "semillas": list(range(10)),
        "procesos": 16,
    }
    prueba = "prueba" in sys.argv[1:]
    trabajos = list(product(barrido["tasa_aprendizaje"], barrido["pasos_entre_copias"],
                            barrido["semillas"]))
    if prueba:
        EPISODIOS_PRUEBA = 20
        trabajos = trabajos[:2]
        config["semillas"]["episodios_evaluacion"] = 3
    print(f"{len(trabajos)} entrenamientos en total, repartidos entre los hilos del procesador...")

    inicio = time.time()
    if prueba:
        filas = [una_prueba(t) for t in trabajos]
    else:
        procesos = 16   # entrenamientos a la vez (el portátil tiene 32 hilos; con 10 también vale, más lento)
        filas = []
        with ProcessPoolExecutor(max_workers=procesos) as pool:
            futuros = [pool.submit(una_prueba, t) for t in trabajos]
            for k, f in enumerate(as_completed(futuros), 1):
                filas.append(f.result())
                gastado = time.time() - inicio
                faltan = gastado / k * (len(trabajos) - k)
                print(f"  {k}/{len(trabajos)} hechos · llevo {gastado/60:.0f} min · faltan unos {faltan/60:.0f} min", flush=True)
    print(f"Terminado en {time.time() - inicio:.0f} segundos")

    df = pd.DataFrame(filas)
    if prueba:
        print(df.to_string()); print("Prueba correcta: no se ha guardado nada."); sys.exit(0)
    df.to_csv(RAIZ / "results" / "barrido_ddqn.csv", index=False)

    print("\nMedia entre semillas (filas: tasa de aprendizaje, columnas: pasos entre copias):")
    print(df.pivot_table(index="tasa_aprendizaje", columns="pasos_entre_copias",
                         values="beneficio_medio", aggfunc="mean").round(0).to_string())
    print("\nDesviación entre semillas (más baja = resultado más fiable):")
    print(df.pivot_table(index="tasa_aprendizaje", columns="pasos_entre_copias",
                         values="beneficio_medio", aggfunc="std").round(0).to_string())
