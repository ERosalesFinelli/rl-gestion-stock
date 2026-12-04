"""Entrenamiento de la DQN: juntar la red, el almacén de recuerdos y el entorno."""
import time

import torch

from rlstock.agente_dqn import AgenteDQN
from rlstock.almacen import AlmacenRecuerdos
from rlstock.entorno import crear_entorno


class PoliticaDQN:
    """Juega mirando la red SIN explorar (epsilon = 0) y SIN aprender.

    Tiene el método 'actuar', igual que el azar, el base-stock y la libreta, para poder
    usar la misma función 'evaluar' con todos.
    """

    def __init__(self, agente):
        self.agente = agente

    def actuar(self, obs):
        return self.agente.elegir(obs, epsilon=0.0)


def entrenar_dqn(config, semilla, dispositivo="cpu", episodios=None, doble=None):
    """Entrena una DQN jugando 'episodios' meses de 30 días.

    Si doble es True se usa Double DQN; si es None se mira "doble" en el bloque dqn del YAML.
    Devuelve (agente, beneficios de cada mes de entrenamiento, segundos que ha tardado).
    """
    hp = config["dqn"]
    episodios = episodios or hp["episodios"]
    doble = hp.get("doble", False) if doble is None else doble
    env = crear_entorno(config, discreto=True)
    n_entradas = env.observation_space.shape[0]

    agente = AgenteDQN(n_entradas, env.action_space.n, hp["escala_obs"], hp["gamma"],
                       dispositivo, semilla, hp["neuronas"], hp["tasa_aprendizaje"],
                       hp["escala_recompensa"], doble)
    almacen = AlmacenRecuerdos(hp["capacidad"], n_entradas, semilla)

    # epsilon baja de eps_inicial a eps_final durante la primera 'fraccion_exploracion' de los meses
    mes_minimo = max(1, int(hp["fraccion_exploracion"] * episodios))
    decaimiento = (hp["eps_final"] / hp["eps_inicial"]) ** (1 / mes_minimo)
    epsilon = hp["eps_inicial"]

    inicio = time.time()
    beneficios, pasos = [], 0
    for ep in range(episodios):
        obs, _ = env.reset(seed=semilla) if ep == 0 else env.reset()
        total, fin = 0.0, False
        while not fin:
            accion = agente.elegir(obs, epsilon)
            obs_nuevo, recompensa, terminado, truncado, _ = env.step(accion)
            almacen.guardar(obs, accion, recompensa, obs_nuevo, terminado)
            obs = obs_nuevo
            total += recompensa
            pasos += 1

            if len(almacen) >= hp["pasos_antes_de_aprender"]:          # ya hay recuerdos suficientes
                agente.aprender(almacen.muestrear(hp["tamano_lote"], dispositivo))
            if pasos % hp["pasos_entre_copias"] == 0:                    # renovar la red objetivo
                agente.actualizar_objetivo()
            fin = terminado or truncado
        beneficios.append(total)
        epsilon = max(hp["eps_final"], epsilon * decaimiento)

    if str(dispositivo).startswith("cuda"):
        torch.cuda.synchronize()               # esperar a que la GPU termine antes de parar el reloj
    return agente, beneficios, time.time() - inicio
