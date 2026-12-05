"""El almacén de recuerdos (replay buffer) de la DQN."""
import numpy as np
import torch


class AlmacenRecuerdos:
    """Guarda las últimas 'capacidad' experiencias y reparte trozos al azar para aprender.

    Una experiencia (un 'recuerdo') son seis cosas:
      el parte de la mañana, el pedido que se hizo, lo que se ganó, el parte de después,
      si el episodio terminó de verdad y cuántos días pasaron entre un parte y el otro.
    (Con la DQN normal pasa 1 día; con retornos a n pasos pueden ser hasta n días.)
    Cuando se llena, los recuerdos nuevos pisan a los más antiguos.
    """

    def __init__(self, capacidad, n_entradas, semilla=0):
        self.capacidad = capacidad
        self.partes = np.zeros((capacidad, n_entradas), dtype=np.float32)
        self.acciones = np.zeros(capacidad, dtype=np.int64)
        self.recompensas = np.zeros(capacidad, dtype=np.float32)
        self.partes_nuevos = np.zeros((capacidad, n_entradas), dtype=np.float32)
        self.terminados = np.zeros(capacidad, dtype=np.float32)
        self.pasos = np.ones(capacidad, dtype=np.float32)       # días que cubre cada recuerdo
        self.posicion = 0                      # dónde se guardará el próximo recuerdo
        self.guardados = 0                     # cuántos recuerdos hay (máximo 'capacidad')
        self.rng = np.random.default_rng(semilla)

    def __len__(self):
        return self.guardados

    def guardar(self, parte, accion, recompensa, parte_nuevo, terminado, pasos=1):
        i = self.posicion
        self.partes[i] = parte
        self.acciones[i] = accion
        self.recompensas[i] = recompensa
        self.partes_nuevos[i] = parte_nuevo
        self.terminados[i] = float(terminado)
        self.pasos[i] = pasos
        self.posicion = (i + 1) % self.capacidad          # al llegar al final, vuelve al principio
        self.guardados = min(self.guardados + 1, self.capacidad)

    def muestrear(self, tamano, dispositivo="cpu"):
        """Saca 'tamano' recuerdos al azar y los devuelve ya como tensores de PyTorch."""
        elegidos = self.rng.integers(0, self.guardados, size=tamano)
        return (
            torch.as_tensor(self.partes[elegidos], device=dispositivo),
            torch.as_tensor(self.acciones[elegidos], device=dispositivo),
            torch.as_tensor(self.recompensas[elegidos], device=dispositivo),
            torch.as_tensor(self.partes_nuevos[elegidos], device=dispositivo),
            torch.as_tensor(self.terminados[elegidos], device=dispositivo),
            torch.as_tensor(self.pasos[elegidos], device=dispositivo),
        )
