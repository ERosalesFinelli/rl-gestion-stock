"""Pruebas del agente DQN:  python tests/test_agente_dqn.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch

from rlstock.agente_dqn import AgenteDQN

ESCALA = [1.0] * 15


def hacer_agente(gamma=0.9, **extra):
    return AgenteDQN(n_entradas=15, n_acciones=5, escala=ESCALA, gamma=gamma, semilla=0, **extra)


def lote_de_juguete(n=16):
    """Un puñado de recuerdos inventados (siempre los mismos)."""
    g = torch.Generator().manual_seed(1)
    return (torch.rand(n, 15, generator=g), torch.randint(0, 5, (n,), generator=g),
            torch.randn(n, generator=g), torch.rand(n, 15, generator=g), torch.zeros(n))


# ---------- red objetivo ----------
def test_la_copia_empieza_igual_y_se_queda_quieta():
    ag = hacer_agente()
    parte = torch.rand(3, 15)
    assert torch.equal(ag.red(parte), ag.red_objetivo(parte))        # al principio, iguales

    with torch.no_grad():                                            # "enseñamos" algo a la red actual
        ag.red.capas[-1].bias += 1.0
    assert not torch.equal(ag.red(parte), ag.red_objetivo(parte))    # la copia NO ha cambiado

    ag.actualizar_objetivo()
    assert torch.equal(ag.red(parte), ag.red_objetivo(parte))        # ahora vuelven a ser iguales


def test_la_red_objetivo_no_se_aprende():
    ag = hacer_agente()
    assert all(not p.requires_grad for p in ag.red_objetivo.parameters())
    assert all(p.requires_grad for p in ag.red.parameters())


def test_nota_objetivo_a_mano():
    ag = hacer_agente(gamma=0.9)
    with torch.no_grad():                    # red objetivo trucada: da siempre las notas 0,1,2,3,4
        ag.red_objetivo.capas[-1].weight.zero_()
        ag.red_objetivo.capas[-1].bias.copy_(torch.arange(5.0))
    recompensas = torch.tensor([10.0, 10.0])
    partes_nuevos = torch.rand(2, 15)
    terminados = torch.tensor([0.0, 1.0])
    objetivo = ag.calcular_objetivo(recompensas, partes_nuevos, terminados)
    # Día normal:  10 + 0,9 * 4 = 13,6      Día final:  10 (no hay mañana)
    assert torch.allclose(objetivo, torch.tensor([13.6, 10.0]))


def test_escala_de_la_recompensa():
    ag = hacer_agente(gamma=0.9, escala_recompensa=10.0)
    with torch.no_grad():
        ag.red_objetivo.capas[-1].weight.zero_()
        ag.red_objetivo.capas[-1].bias.copy_(torch.arange(5.0))
    objetivo = ag.calcular_objetivo(torch.tensor([50.0]), torch.rand(1, 15), torch.tensor([0.0]))
    assert torch.allclose(objetivo, torch.tensor([5.0 + 0.9 * 4]))   # 50/10 + 0,9*4 = 8,6


# ---------- elegir ----------
def test_elegir_sin_explorar_da_la_mejor():
    ag = hacer_agente()
    parte = torch.rand(15)
    mejor = int(ag.red(parte).argmax())
    assert all(ag.elegir(parte, 0.0) == mejor for _ in range(20))


def test_elegir_explorando_prueba_de_todo():
    ag = hacer_agente()
    parte = torch.rand(15)
    assert {ag.elegir(parte, 1.0) for _ in range(200)} == {0, 1, 2, 3, 4}


# ---------- aprender ----------
def test_aprender_reduce_el_error():
    ag = hacer_agente()
    lote = lote_de_juguete()
    primero = float(ag.aprender(lote))
    for _ in range(200):
        ultimo = float(ag.aprender(lote))
    assert ultimo < primero * 0.5, (primero, ultimo)       # el error baja mucho repitiendo el mismo lote


def test_aprender_cambia_la_red_pero_no_la_objetivo():
    ag = hacer_agente()
    antes_red = [p.clone() for p in ag.red.parameters()]
    antes_obj = [p.clone() for p in ag.red_objetivo.parameters()]
    ag.aprender(lote_de_juguete())
    assert any(not torch.equal(a, p) for a, p in zip(antes_red, ag.red.parameters()))
    assert all(torch.equal(a, p) for a, p in zip(antes_obj, ag.red_objetivo.parameters()))


def test_double_dqn_elige_con_la_red_y_valora_con_la_objetivo():
    torch.manual_seed(1)
    normal = AgenteDQN(15, 125, [1.0] * 15, gamma=0.9, doble=False)
    doble = AgenteDQN(15, 125, [1.0] * 15, gamma=0.9, doble=True)
    # La red actual se desvía de su copia, para que las dos tengan opiniones distintas
    for ag in (normal, doble):
        with torch.no_grad():
            for p in ag.red.parameters():
                p.add_(torch.randn_like(p) * 0.5)
    partes_nuevos = torch.rand(32, 15)
    recompensas, terminados = torch.zeros(32), torch.zeros(32)

    objetivo_doble = doble.calcular_objetivo(recompensas, partes_nuevos, terminados)
    objetivo_normal = normal.calcular_objetivo(recompensas, partes_nuevos, terminados)

    # A mano: la red actual elige, la objetivo valora
    elegida = doble.red(partes_nuevos).argmax(dim=1)
    nota = doble.red_objetivo(partes_nuevos)[torch.arange(32), elegida]
    assert torch.allclose(objetivo_doble, 0.9 * nota)
    # Valorar una acción cualquiera nunca da más que la mejor: el doble nunca sobrestima más que el normal
    assert (objetivo_doble <= objetivo_normal + 1e-6).all()
    assert not torch.allclose(objetivo_doble, objetivo_normal)


def test_retorno_a_n_pasos_descuenta_con_gamma_elevado_a_los_dias():
    ag = hacer_agente(gamma=0.5, escala_recompensa=1.0)
    partes_nuevos = torch.rand(3, 15)
    recompensas, terminados = torch.tensor([1.0, 2.0, 3.0]), torch.zeros(3)
    un_dia = ag.calcular_objetivo(recompensas, partes_nuevos, terminados)
    con_pasos = ag.calcular_objetivo(recompensas, partes_nuevos, terminados, torch.tensor([1.0, 2.0, 3.0]))
    nota = ag.red_objetivo(partes_nuevos).max(dim=1).values
    assert torch.allclose(un_dia, recompensas + 0.5 * nota)
    assert torch.allclose(con_pasos, recompensas + torch.tensor([0.5, 0.25, 0.125]) * nota)


def test_guardar_n_pasos_suma_los_beneficios_descontados():
    import numpy as np
    from collections import deque
    from rlstock.almacen import AlmacenRecuerdos
    from rlstock.entrenamiento_dqn import _guardar_n_pasos
    alm = AlmacenRecuerdos(capacidad=5, n_entradas=2)
    cola = deque([(np.array([1.0, 1.0]), 7, 10.0), (np.array([2.0, 2.0]), 8, 20.0), (np.array([3.0, 3.0]), 9, 30.0)])
    _guardar_n_pasos(alm, cola, 0.5, np.array([4.0, 4.0]), False)
    assert len(alm) == 1
    assert alm.acciones[0] == 7                         # empieza en el día más antiguo
    assert alm.recompensas[0] == 10 + 0.5 * 20 + 0.25 * 30
    assert alm.pasos[0] == 3 and alm.terminados[0] == 0
    assert alm.partes_nuevos[0].tolist() == [4.0, 4.0]


if __name__ == "__main__":
    test_la_copia_empieza_igual_y_se_queda_quieta()
    test_la_red_objetivo_no_se_aprende()
    test_nota_objetivo_a_mano()
    test_escala_de_la_recompensa()
    test_elegir_sin_explorar_da_la_mejor()
    test_elegir_explorando_prueba_de_todo()
    test_aprender_reduce_el_error()
    test_aprender_cambia_la_red_pero_no_la_objetivo()
    test_double_dqn_elige_con_la_red_y_valora_con_la_objetivo()
    test_retorno_a_n_pasos_descuenta_con_gamma_elevado_a_los_dias()
    test_guardar_n_pasos_suma_los_beneficios_descontados()
    print("Todo correcto")
