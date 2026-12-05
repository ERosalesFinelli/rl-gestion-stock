"""Pruebas del almacén de recuerdos:  python tests/test_almacen.py"""
import sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import torch

from rlstock.almacen import AlmacenRecuerdos


def guardar_n(alm, n):
    """Guarda n recuerdos reconocibles: el recuerdo k tiene parte = k, acción = k, recompensa = 10*k."""
    for k in range(n):
        alm.guardar(np.full(3, k), k, 10.0 * k, np.full(3, k + 1), k == 4)


def test_crece_y_se_llena():
    alm = AlmacenRecuerdos(capacidad=3, n_entradas=3)
    assert len(alm) == 0
    guardar_n(alm, 2)
    assert len(alm) == 2
    guardar_n(alm, 5)                       # ya no caben: el máximo es 3
    assert len(alm) == 3


def test_pisa_los_mas_antiguos():
    alm = AlmacenRecuerdos(capacidad=3, n_entradas=3)
    guardar_n(alm, 5)                       # guarda los recuerdos 0,1,2,3,4
    # quedan el 3, el 4 y el 2 (el 0 y el 1 se han pisado)
    assert sorted(alm.acciones.tolist()) == [2, 3, 4]


def test_forma_y_tipos_de_la_muestra():
    alm = AlmacenRecuerdos(capacidad=10, n_entradas=3)
    guardar_n(alm, 10)
    partes, acciones, recompensas, nuevos, terminados, pasos = alm.muestrear(4)
    assert partes.shape == (4, 3) and nuevos.shape == (4, 3)
    assert acciones.shape == (4,) and acciones.dtype == torch.int64
    assert recompensas.shape == (4,) and terminados.shape == (4,)
    assert partes.dtype == torch.float32 and pasos.shape == (4,)


def test_los_datos_de_un_recuerdo_van_juntos():
    alm = AlmacenRecuerdos(capacidad=10, n_entradas=3)
    guardar_n(alm, 10)
    partes, acciones, recompensas, nuevos, terminados, pasos = alm.muestrear(8)
    assert torch.equal(partes[:, 0].long(), acciones)                 # parte k <-> acción k
    assert torch.allclose(recompensas, 10.0 * acciones.float())       # recompensa 10*k
    assert torch.equal(nuevos[:, 0], partes[:, 0] + 1)                # parte nuevo = k+1
    assert torch.equal(terminados, (acciones == 4).float())           # solo el 4 es final
    assert torch.equal(pasos, torch.ones(8))                          # por defecto cada recuerdo cubre 1 día


def test_misma_semilla_misma_muestra():
    a = AlmacenRecuerdos(capacidad=10, n_entradas=3, semilla=7)
    b = AlmacenRecuerdos(capacidad=10, n_entradas=3, semilla=7)
    guardar_n(a, 10)
    guardar_n(b, 10)
    assert torch.equal(a.muestrear(6)[1], b.muestrear(6)[1])


if __name__ == "__main__":
    test_crece_y_se_llena()
    test_pisa_los_mas_antiguos()
    test_forma_y_tipos_de_la_muestra()
    test_los_datos_de_un_recuerdo_van_juntos()
    test_misma_semilla_misma_muestra()
    print("Todo correcto")
