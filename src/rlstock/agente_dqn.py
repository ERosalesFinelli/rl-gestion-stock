"""El agente DQN: la red que decide, su copia lenta (red objetivo) y cómo aprende."""
import copy

import numpy as np
import torch
import torch.nn as nn

from rlstock.red_q import RedQ


class AgenteDQN:
    def __init__(self, n_entradas, n_acciones, escala, gamma, dispositivo="cpu", semilla=0,
                 neuronas=128, tasa_aprendizaje=1e-3, escala_recompensa=1.0):
        torch.manual_seed(semilla)             # los pesos iniciales (al azar) serán siempre los mismos
        self.rng = np.random.default_rng(semilla)
        self.n_acciones = n_acciones
        self.gamma = gamma
        self.escala_recompensa = escala_recompensa
        self.dispositivo = dispositivo
        self.red = RedQ(n_entradas, n_acciones, escala, neuronas).to(dispositivo)
        # La red objetivo es una COPIA de la red, que se queda quieta y se actualiza solo de vez en cuando
        self.red_objetivo = copy.deepcopy(self.red)
        for p in self.red_objetivo.parameters():
            p.requires_grad_(False)            # esta copia nunca se corrige directamente
        self.optimizador = torch.optim.Adam(self.red.parameters(), lr=tasa_aprendizaje)
        self.perdida = nn.SmoothL1Loss()       # error de Huber

    # ---------- decidir ----------
    def elegir(self, parte, epsilon):
        """Con probabilidad epsilon, un pedido al azar; si no, el de nota más alta según la red."""
        if self.rng.random() < epsilon:
            return int(self.rng.integers(self.n_acciones))
        with torch.no_grad():
            parte = torch.as_tensor(parte, dtype=torch.float32, device=self.dispositivo)
            return int(self.red(parte).argmax())

    # ---------- la red objetivo ----------
    def actualizar_objetivo(self):
        """Pone la red objetivo igual que la red actual (se hace cada cierto número de pasos)."""
        self.red_objetivo.load_state_dict(self.red.state_dict())

    def calcular_objetivo(self, recompensas, partes_nuevos, terminados):
        """La 'respuesta correcta' a la que debe acercarse la red:

            objetivo = recompensa + gamma * (mejor nota de mañana según la red objetivo)

        Si el episodio terminó de verdad, no hay mañana y solo cuenta la recompensa.
        (La recompensa se divide por 'escala_recompensa' para trabajar con números pequeños.)
        """
        with torch.no_grad():                  # aquí no se aprende nada, solo se calcula
            notas_de_manana = self.red_objetivo(partes_nuevos)       # 125 notas por cada parte
            mejor_de_manana = notas_de_manana.max(dim=1).values      # la más alta de cada fila
        return recompensas / self.escala_recompensa + self.gamma * mejor_de_manana * (1.0 - terminados)

    # ---------- aprender ----------
    def aprender(self, lote):
        """Un paso de aprendizaje con un puñado de recuerdos. Devuelve el error de este paso."""
        partes, acciones, recompensas, partes_nuevos, terminados = lote

        notas = self.red(partes)                                           # 125 notas por cada parte
        nota_del_pedido = notas.gather(1, acciones.unsqueeze(1)).squeeze(1)  # solo la del pedido que se hizo
        objetivo = self.calcular_objetivo(recompensas, partes_nuevos, terminados)

        error = self.perdida(nota_del_pedido, objetivo)                    # cuánto se equivocó la red

        self.optimizador.zero_grad()                                       # borrar las correcciones anteriores
        error.backward()                                                   # calcular cómo corregir cada peso
        nn.utils.clip_grad_norm_(self.red.parameters(), 10.0)              # no corregir demasiado de golpe
        self.optimizador.step()                                            # corregir los pesos
        return error.detach()
