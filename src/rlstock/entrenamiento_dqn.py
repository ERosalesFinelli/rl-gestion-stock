"""Entrenamiento de la DQN: juntar la red, el almacén de recuerdos y el entorno."""
import time
from collections import deque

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


def _guardar_n_pasos(almacen, cola, gamma, parte_nuevo, terminado):
    """Convierte los días pendientes de la cola en UN recuerdo de varios días.

    El recuerdo empieza en el parte más antiguo de la cola, suma los beneficios de todos los días
    (cada día vale gamma veces menos que el anterior) y acaba en 'parte_nuevo'.
    """
    parte, accion, _ = cola[0]
    suma = sum(gamma ** k * r for k, (_, _, r) in enumerate(cola))
    almacen.guardar(parte, accion, suma, parte_nuevo, terminado, pasos=len(cola))


def entrenar_dqn(config, semilla, dispositivo="cpu", episodios=None, doble=None, n_pasos=None):
    """Entrena una DQN jugando 'episodios' meses de 30 días.

    n_pasos = cuántos días se suman en cada recuerdo (1 = DQN normal); None = el del YAML.
    Si doble es True se usa Double DQN; si es None se mira "doble" en el bloque dqn del YAML.
    Devuelve (agente, beneficios de cada mes de entrenamiento, segundos que ha tardado).
    """
    hp = config["dqn"]
    episodios = episodios or hp["episodios"]
    doble = hp.get("doble", False) if doble is None else doble
    n_pasos = hp.get("n_pasos", 1) if n_pasos is None else n_pasos
    env = crear_entorno(config, discreto=True, con_posicion=hp.get("posicion", False))
    n_entradas = env.observation_space.shape[0]

    escala = hp["escala_obs"] + (hp["escala_posicion"] if hp.get("posicion", False) else [])
    agente = AgenteDQN(n_entradas, env.action_space.n, escala, hp["gamma"],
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
        cola = deque()                          # los últimos días jugados, pendientes de apuntar
        while not fin:
            accion = agente.elegir(obs, epsilon)
            obs_nuevo, recompensa, terminado, truncado, _ = env.step(accion)
            fin = terminado or truncado
            cola.append((obs, accion, recompensa))
            if len(cola) == n_pasos:                                     # ya hay n días: apuntar el más antiguo
                _guardar_n_pasos(almacen, cola, hp["gamma"], obs_nuevo, terminado)
                cola.popleft()
            if fin:                                                      # fin de mes: apuntar los días que quedan
                while cola:
                    _guardar_n_pasos(almacen, cola, hp["gamma"], obs_nuevo, terminado)
                    cola.popleft()
            obs = obs_nuevo
            total += recompensa
            pasos += 1

            if len(almacen) >= hp["pasos_antes_de_aprender"]:          # ya hay recuerdos suficientes
                agente.aprender(almacen.muestrear(hp["tamano_lote"], dispositivo))
            if pasos % hp["pasos_entre_copias"] == 0:                    # renovar la red objetivo
                agente.actualizar_objetivo()
        beneficios.append(total)
        epsilon = max(hp["eps_final"], epsilon * decaimiento)

    if str(dispositivo).startswith("cuda"):
        torch.cuda.synchronize()               # esperar a que la GPU termine antes de parar el reloj
    return agente, beneficios, time.time() - inicio
