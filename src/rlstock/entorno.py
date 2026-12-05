"""Creación del entorno de la tienda y conversión de las acciones a 125 opciones discretas."""
import gymnasium as gym
import numpy as np
import gym_invmgmt  # noqa: F401  (al importarlo se registra el entorno)


class AccionesDiscretas(gym.ActionWrapper):
    """Convierte los 3 pedidos continuos en UNA decisión entre 125 opciones.

    Cada pedido (tienda, distribuidor, fábrica) puede tomar uno de 5 niveles.
    La acción 0..124 se traduce a una terna de niveles. Ejemplo con niveles
    [0, 10, 20, 40, 80]: la acción 62 equivale a pedir (20, 20, 20).
    """

    def __init__(self, env, niveles):
        super().__init__(env)
        self.niveles = np.array(niveles, dtype=np.float64)
        self.k = len(self.niveles)
        self.action_space = gym.spaces.Discrete(self.k ** 3)

    def action(self, accion):
        i, j, l = np.unravel_index(int(accion), (self.k, self.k, self.k))
        return np.array([self.niveles[i], self.niveles[j], self.niveles[l]])


class ConPosicionInventario(gym.ObservationWrapper):
    """Añade al parte 5 números ya calculados: la 'posición de inventario' (lo que hay + lo que viene de camino).

    Es lo que mira el base-stock para decidir. Con estos números la red no tiene que deducir las sumas sola.
    Parte original: [demanda, sin atender, stock tienda, stock distribuidor, stock fábrica,
                     4 pedidos en camino a la tienda, 4 pedidos en camino al distribuidor, día, multiplicador]
    Números nuevos: posición tienda, posición distribuidor, posición fábrica,
                    posición tienda+distribuidor, posición de los tres juntos.
    """

    def __init__(self, env):
        super().__init__(env)
        n = env.observation_space.shape[0]
        self.observation_space = gym.spaces.Box(-1e6, 1e6, shape=(n + 5,), dtype=np.float64)

    def observation(self, obs):
        tienda = obs[2] + obs[5:9].sum()
        distribuidor = obs[3] + obs[9:13].sum()
        fabrica = obs[4]
        extra = [tienda, distribuidor, fabrica, tienda + distribuidor, tienda + distribuidor + fabrica]
        return np.concatenate([obs, extra])


def crear_entorno(config, discreto=True, con_posicion=False):
    """Crea el entorno. Con discreto=True el agente elige entre 125 acciones.
    Con con_posicion=True el parte lleva 5 números extra (posiciones de inventario)."""
    env = gym.make(config["entorno"]["id"])
    if con_posicion:
        env = ConPosicionInventario(env)
    if discreto:
        env = AccionesDiscretas(env, config["acciones"]["niveles"])
    return env
