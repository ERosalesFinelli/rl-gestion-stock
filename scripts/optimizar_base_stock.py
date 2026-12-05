"""Busca los mejores niveles S del base-stock (los de antes eran puestos a mano).

Se prueban muchas combinaciones (tienda, distribuidor, fábrica) en los meses de VALIDACIÓN (2000...).
Se hace dos veces: con pedidos libres (el base-stock clásico) y con los mismos 5 niveles de pedido
que usan la libreta y el DQN (comparación justa). Las mejores se miden en los meses de EXAMEN (1000...).

Uso (desde la carpeta principal del repositorio):
    python scripts/optimizar_base_stock.py
"""
import sys
import time
from concurrent.futures import ProcessPoolExecutor
from itertools import product
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import pandas as pd

from rlstock.baselines import BaseStock, BaseStockDiscreto
from rlstock.config import cargar_config, RAIZ
from rlstock.entorno import crear_entorno
from rlstock.evaluacion import evaluar


def crear_politica(env, config, variante, niveles_s):
    if variante == "libre":
        return BaseStock(env, niveles_s)
    return BaseStockDiscreto(env, niveles_s, config["acciones"]["niveles"])


def una_prueba(trabajo):
    variante, niveles_s = trabajo
    config = cargar_config()
    env = crear_entorno(config, discreto=False)
    r = evaluar(env, crear_politica(env, config, variante, niveles_s),
                config["semillas"]["validacion_inicio"], config["semillas"]["episodios_evaluacion"])
    return {"variante": variante, "S_tienda": niveles_s[0], "S_distribuidor": niveles_s[1],
            "S_fabrica": niveles_s[2], "beneficio_validacion": r.mean()}


if __name__ == "__main__":
    config = cargar_config()
    rejilla = config["barrido_base_stock"]
    combinaciones = list(product(rejilla["tienda"], rejilla["distribuidor"], rejilla["fabrica"]))
    trabajos = [(v, s) for v in ("libre", "discreto") for s in combinaciones]
    print(f"{len(trabajos)} pruebas (2 variantes x {len(combinaciones)} combinaciones)...")

    inicio = time.time()
    with ProcessPoolExecutor(max_workers=rejilla["procesos"]) as pool:
        filas = list(pool.map(una_prueba, trabajos, chunksize=20))
    print(f"Terminado en {time.time() - inicio:.0f} segundos")
    df = pd.DataFrame(filas)
    (RAIZ / "results").mkdir(exist_ok=True)
    df.to_csv(RAIZ / "results" / "barrido_base_stock.csv", index=False)

    ini = config["semillas"]["evaluacion_inicio"]
    n = config["semillas"]["episodios_evaluacion"]
    env = crear_entorno(config, discreto=False)
    examen = []
    print("\nMEJOR de cada variante (elegida en validación) medida en el EXAMEN:")
    for variante in ("libre", "discreto"):
        mejor = df[df.variante == variante].sort_values("beneficio_validacion").iloc[-1]
        s = [int(mejor.S_tienda), int(mejor.S_distribuidor), int(mejor.S_fabrica)]
        r = evaluar(env, crear_politica(env, config, variante, s), ini, n)
        print(f"  {variante:>8}: S={s}  validación {mejor.beneficio_validacion:,.0f}  "
              f"examen {r.mean():,.0f} ± {r.std():,.0f}")
        for k, b in enumerate(r):
            examen.append({"agente": f"base_stock_optimo_{variante}", "semilla_episodio": ini + k,
                           "beneficio": b, "S": str(s)})
    pd.DataFrame(examen).to_csv(RAIZ / "results" / "base_stock_optimo.csv", index=False)
    print("Guardado en results/ (barrido_base_stock.csv y base_stock_optimo.csv)")
