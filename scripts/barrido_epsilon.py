"""Ronda 2 del barrido: cuánto tarda epsilon en llegar a su mínimo.

alfa y gamma se quedan FIJOS en los mejores de la ronda 1 (ver base.yaml).
En vez de dar el multiplicador, se da el MES en que epsilon llega al mínimo;
el multiplicador se calcula solo:   multiplicador = (eps_final / eps_inicial) ** (1 / mes)

Uso (desde la carpeta principal del repositorio):
    python scripts/barrido_epsilon.py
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
    """Entrena UNA libreta con UN ritmo de bajada de epsilon y UNA semilla, y la evalúa."""
    mes_minimo, semilla = trabajo
    config = cargar_config()
    barrido = config["barrido_epsilon"]
    hp = config["q_learning"]
    decaimiento = (hp["eps_final"] / hp["eps_inicial"]) ** (1 / mes_minimo)
    agente, _ = entrenar(config, barrido["alfa"], barrido["gamma"], hp["eps_inicial"],
                         hp["eps_final"], decaimiento, hp["episodios"], semilla)
    env = crear_entorno(config, discreto=True)
    politica = PoliticaLibreta(agente, Discretizador(config["tramos"]))
    # Semillas de VALIDACIÓN (2000...), no las del examen final (1000...)
    r = evaluar(env, politica, config["semillas"]["validacion_inicio"],
                config["semillas"]["episodios_evaluacion"])
    return {"mes_minimo": mes_minimo, "decaimiento": decaimiento, "semilla": semilla,
            "beneficio_medio": r.mean()}


if __name__ == "__main__":
    config = cargar_config()
    barrido = config["barrido_epsilon"]
    trabajos = list(product(barrido["mes_minimo"], barrido["semillas"]))
    print(f"{len(trabajos)} pruebas en total (alfa={barrido['alfa']}, gamma={barrido['gamma']})...")

    inicio = time.time()
    with ProcessPoolExecutor(max_workers=barrido["procesos"]) as pool:
        filas = list(pool.map(una_prueba, trabajos))
    print(f"Terminado en {time.time() - inicio:.0f} segundos")

    df = pd.DataFrame(filas)
    df.to_csv(RAIZ / "results" / "barrido_epsilon.csv", index=False)

    episodios = config["q_learning"]["episodios"]
    resumen = (df.groupby("mes_minimo")
                 .agg(decaimiento=("decaimiento", "first"),
                      media=("beneficio_medio", "mean"),
                      desviacion=("beneficio_medio", "std"))
                 .round({"decaimiento": 4, "media": 0, "desviacion": 0}).reset_index())
    resumen.insert(1, "porcentaje", (100 * resumen["mes_minimo"] / episodios).round(0))
    print("\nResultados (llega al mínimo en el mes..., % del entrenamiento, multiplicador, media y desviación):")
    print(resumen.to_string(index=False))
