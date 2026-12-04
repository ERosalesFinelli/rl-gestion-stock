"""Pruebas de la red de la DQN:  python tests/test_red_q.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rlstock.config import cargar_config
from rlstock.entorno import crear_entorno
from rlstock.red_q import RedQ

config = cargar_config()
escala = config["dqn"]["escala_obs"]


def test_forma_de_la_salida():
    red = RedQ(15, 125, escala)
    partes = torch.rand(4, 15) * 100                 # 4 partes inventados
    notas = red(partes)
    assert notas.shape == (4, 125)                   # 125 notas por cada parte


def test_numero_de_parametros():
    red = RedQ(15, 125, escala)
    n = sum(p.numel() for p in red.parameters())
    # 15*128+128  +  128*128+128  +  128*125+125
    assert n == 34685, n


def test_la_escala_no_se_aprende():
    red = RedQ(15, 125, escala)
    assert "escala" not in dict(red.named_parameters())     # es fija
    assert len(escala) == 15


def test_con_un_parte_real():
    env = crear_entorno(config, discreto=True)
    obs, _ = env.reset(seed=0)
    red = RedQ(15, env.action_space.n, escala)
    notas = red(torch.as_tensor(obs, dtype=torch.float32))
    assert notas.shape == (125,)
    assert 0 <= int(notas.argmax()) < 125            # elige un pedido válido


if __name__ == "__main__":
    test_forma_de_la_salida()
    test_numero_de_parametros()
    test_la_escala_no_se_aprende()
    test_con_un_parte_real()
    print("Todo correcto")
