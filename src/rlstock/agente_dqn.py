"""El agente DQN: la red que decide, su copia lenta (red objetivo) y cómo aprende."""
import copy

import numpy as np
import torch
import torch.nn as nn

from rlstock.red_q import RedQ


class AgenteDQN:
    def __init__(self, n_entradas, n_acciones, escala, gamma, dispositivo="cpu", semilla=0,
                 neuronas=128, tasa_aprendizaje=1e-3, escala_recompensa=1.0, doble=False):
        torch.manual_seed(semilla)             # los pesos iniciales (al azar) serán siempre los mismos
        self.rng = np.random.default_rng(semilla)
        self.n_acciones = n_acciones
        self.gamma = gamma
        self.escala_recompensa = escala_recompensa
        self.doble = doble                     # True = Double DQN, False = DQN normal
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

    def calcular_objetivo(self, recompensas, partes_nuevos, terminados, pasos=None):
        """La 'respuesta correcta' a la que debe acercarse la red:

            objetivo = recompensa + gamma * (nota de mañana)

        Si el episodio terminó de verdad, no hay mañana y solo cuenta la recompensa.
        (La recompensa se divide por 'escala_recompensa' para trabajar con números pequeños.)

        Con retornos a n pasos, 'recompensas' ya es la suma de varios días (descontados) y el futuro
        se descuenta con gamma elevado al número de días que pasaron ('pasos'). Por defecto, 1 día.

        DQN normal:  la nota de mañana es la MEJOR nota según la red objetivo (elige y valora la misma red).
        Double DQN:  la red ACTUAL elige la mejor acción de mañana y la red OBJETIVO le pone la nota.
        """
        with torch.no_grad():                  # aquí no se aprende nada, solo se calcula
            notas_objetivo = self.red_objetivo(partes_nuevos)        # 125 notas por cada parte
            if self.doble:
                elegida = self.red(partes_nuevos).argmax(dim=1, keepdim=True)    # quién elige: la red actual
                nota_de_manana = notas_objetivo.gather(1, elegida).squeeze(1)    # quién valora: la objetivo
            else:
                nota_de_manana = notas_objetivo.max(dim=1).values                # elige y valora la objetivo
        descuento = self.gamma if pasos is None else self.gamma ** pasos
        return recompensas / self.escala_recompensa + descuento * nota_de_manana * (1.0 - terminados)

    # ---------- aprender ----------
    def aprender(self, lote):
        """Un paso de aprendizaje con un puñado de recuerdos. Devuelve el error de este paso."""
        partes, acciones, recompensas, partes_nuevos, terminados = lote[:5]
        pasos = lote[5] if len(lote) > 5 else None                         # días que cubre cada recuerdo

        notas = self.red(partes)                                           # 125 notas por cada parte
        nota_del_pedido = notas.gather(1, acciones.unsqueeze(1)).squeeze(1)  # solo la del pedido que se hizo
        objetivo = self.calcular_objetivo(recompensas, partes_nuevos, terminados, pasos)

        error = self.perdida(nota_del_pedido, objetivo)                    # cuánto se equivocó la red

        self.optimizador.zero_grad()                                       # borrar las correcciones anteriores
        error.backward()                                                   # calcular cómo corregir cada peso
        nn.utils.clip_grad_norm_(self.red.parameters(), 10.0)              # no corregir demasiado de golpe
        self.optimizador.step()                                            # corregir los pesos
        return error.detach()
