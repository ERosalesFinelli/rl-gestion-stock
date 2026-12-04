"""La red neuronal de la DQN: recibe el parte (15 números) y da una nota para cada pedido."""
import torch
import torch.nn as nn


class RedQ(nn.Module):
    """Red 'Q': de los 15 números del parte a una nota por cada uno de los 125 pedidos.

    escala: lista con 15 números, uno por dato del parte. Cada dato se divide por su
    escala para que todos queden más o menos entre 0 y 1 (si no, el stock de 400
    'taparía' a la demanda de 20 y la red aprendería mal).
    """

    def __init__(self, n_entradas, n_acciones, escala, neuronas=128):
        super().__init__()
        # 'buffer' = número fijo que viaja con la red (a la GPU, al guardarla...) pero no se aprende
        self.register_buffer("escala", torch.as_tensor(escala, dtype=torch.float32))
        self.capas = nn.Sequential(
            nn.Linear(n_entradas, neuronas), nn.ReLU(),
            nn.Linear(neuronas, neuronas), nn.ReLU(),
            nn.Linear(neuronas, n_acciones),
        )

    def forward(self, parte):
        return self.capas(parte / self.escala)
