"""Primera prueba de la DQN: entrena una semilla en la CPU y en la GPU y compara.

Uso (desde la carpeta principal del repositorio):
    python scripts/prueba_dqn.py            # con los episodios de base.yaml
    python scripts/prueba_dqn.py 300        # prueba rápida con 300 episodios
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from rlstock.config import cargar_config
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import entrenar_dqn, PoliticaDQN
from rlstock.evaluacion import evaluar

config = cargar_config()
episodios = int(sys.argv[1]) if len(sys.argv) > 1 else config["dqn"]["episodios"]
ini = config["semillas"]["evaluacion_inicio"]
n = config["semillas"]["episodios_evaluacion"]
env = crear_entorno(config, discreto=True)

dispositivos = ["cpu"] + (["cuda"] if torch.cuda.is_available() else [])
for disp in dispositivos:
    print(f"\n=== Entrenando {episodios} meses en: {disp} ===")
    agente, historial, segundos = entrenar_dqn(config, semilla=0, dispositivo=disp, episodios=episodios)
    r = evaluar(env, PoliticaDQN(agente), ini, n)       # examen: sin explorar y sin aprender
    ultimos = np.mean(historial[-100:])
    print(f"Tiempo de entrenamiento: {segundos:.0f} s")
    print(f"Beneficio medio en los últimos 100 meses de entrenamiento: {ultimos:,.0f}")
    print(f"Examen (50 meses nuevos): media {r.mean():,.0f}  desviación {r.std():,.0f}")
