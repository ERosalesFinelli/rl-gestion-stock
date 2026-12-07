"""Genera la presentación interactiva (presentacion/index.html) con los resultados y modelos REALES del repositorio.

La página es un único archivo HTML que funciona sin internet. Lleva dentro:
  - los resultados (CSV) de todos los experimentos,
  - los 50 meses de examen jugados por el azar, el DQN y el base-stock,
  - los pesos de las 5 redes DQN y las 5 libretas (para calcular en directo "qué pediría cada agente").

Necesita haber ejecutado antes todos los experimentos (run_baselines, optimizar_base_stock, entrenar_q,
entrenar_dqn, entrenar_dqn doble, entrenar_dqn 6000, barrido_*, ablacion_dqn).

Uso (desde la carpeta principal del repositorio):
    python scripts/generar_presentacion.py
"""
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import numpy as np
import pandas as pd
import torch

from rlstock.agente_dqn import AgenteDQN
from rlstock.baselines import AgenteAzar, BaseStock, BaseStockDiscreto
from rlstock.config import cargar_config, RAIZ
from rlstock.discretizador import Discretizador
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import PoliticaDQN

config = cargar_config()
RES = RAIZ / "results"
SEMILLAS = [0, 1, 2, 3, 4]


def csv(nombre):
    return pd.read_csv(RES / nombre)


def r(x, n=1):
    return round(float(x), n)


# ------------------------------------------------------------------ resultados del examen
def por_semilla(nombre):
    df = csv(nombre)
    return {int(s): [r(v, 2) for v in g.sort_values("episodio_eval").beneficio] for s, g in df.groupby("semilla")}


def referencias():
    base = csv("baselines.csv")
    opt = csv("base_stock_optimo.csv")
    lista = lambda df, nombre: [r(v, 2) for v in df[df.agente == nombre].sort_values("semilla_episodio").beneficio]
    barrido = csv("barrido_base_stock.csv")
    mejores = {}
    for variante in ("libre", "discreto"):
        fila = barrido[barrido.variante == variante].sort_values("beneficio_validacion").iloc[-1]
        mejores[variante] = [int(fila.S_tienda), int(fila.S_distribuidor), int(fila.S_fabrica)]
    return {
        "azar": lista(base, "azar_125"),
        "azar_continuo": lista(base, "azar"),
        "base_mano": lista(base, "base_stock"),
        "base_optimo_libre": lista(opt, "base_stock_optimo_libre"),
        "base_optimo": lista(opt, "base_stock_optimo_discreto"),
        "S_mano": config["baselines"]["base_stock"]["niveles_objetivo"],
        "S_optimo": mejores["discreto"],
        "S_optimo_libre": mejores["libre"],
    }


def rejilla_base_stock():
    df = csv("barrido_base_stock.csv")
    ejes = {k: sorted(df[c].unique().tolist()) for k, c in
            (("tienda", "S_tienda"), ("distribuidor", "S_distribuidor"), ("fabrica", "S_fabrica"))}
    salida = {"ejes": ejes}
    for variante in ("libre", "discreto"):
        sub = df[df.variante == variante]
        m = np.zeros((len(ejes["tienda"]), len(ejes["distribuidor"]), len(ejes["fabrica"])))
        for _, f in sub.iterrows():
            m[ejes["tienda"].index(f.S_tienda), ejes["distribuidor"].index(f.S_distribuidor),
              ejes["fabrica"].index(f.S_fabrica)] = f.beneficio_validacion
        salida[variante] = np.round(m, 1).tolist()
    return salida


def barrido(nombre, filas, columnas):
    df = csv(nombre)
    return {"filas": sorted(df[filas].unique().tolist()), "columnas": sorted(df[columnas].unique().tolist()),
            "valores": {f"{f}|{c}": [r(v, 1) for v in g.sort_values("semilla").beneficio_medio]
                        for (f, c), g in df.groupby([filas, columnas])}}


def curva(nombre, paso, ventana=100):
    df = csv(nombre)
    tabla = df.pivot(index="episodio", columns="semilla", values="beneficio")
    suave = tabla.rolling(ventana, min_periods=1).mean()
    idx = list(range(0, len(suave), paso)) + [len(suave) - 1]
    return {"x": idx, "media": [r(v) for v in suave.mean(axis=1).iloc[idx]],
            "min": [r(v) for v in suave.min(axis=1).iloc[idx]], "max": [r(v) for v in suave.max(axis=1).iloc[idx]]}


# ------------------------------------------------------------------ agentes
def cargar_dqn(semilla):
    hp = config["dqn"]
    env = crear_entorno(config, discreto=True)
    ag = AgenteDQN(env.observation_space.shape[0], env.action_space.n, hp["escala_obs"], hp["gamma"], "cpu", 0,
                   hp["neuronas"], hp["tasa_aprendizaje"], hp["escala_recompensa"])
    ag.red.load_state_dict(torch.load(RES / "models" / f"dqn_6000m_semilla{semilla}.pt"))
    return ag


def pesos_red(ag):
    capas = [m for m in ag.red.capas if isinstance(m, torch.nn.Linear)]
    redondear = lambda t: np.round(t.detach().numpy().astype(np.float64), 4).ravel().tolist()
    return {"W": [redondear(c.weight) for c in capas], "b": [redondear(c.bias) for c in capas]}


def politicas_q():
    salida = []
    for s in SEMILLAS:
        q = np.load(RES / "models" / f"q_semilla{s}.npy")
        salida.append({"accion": np.argmax(q, axis=1).tolist(), "visitada": (np.abs(q).sum(axis=1) > 0).astype(int).tolist(),
                       "valor": np.round(q.max(axis=1), 1).tolist()})
    return salida


# ------------------------------------------------------------------ meses de examen jugados
def jugar_mes(env, politica, traducir, semilla):
    obs, _ = env.reset(seed=semilla)
    partes, pedidos, beneficios, fin = [obs], [], [], False
    while not fin:
        accion = politica.actuar(obs)
        pedidos.append(np.array(traducir(accion), dtype=float))
        obs, rec, terminado, truncado, _ = env.step(accion)
        partes.append(obs)
        beneficios.append(rec)
        fin = terminado or truncado
    return {"p": np.round(np.array(partes), 1).tolist(), "a": np.round(np.array(pedidos), 0).astype(int).tolist(),
            "r": [r(v, 1) for v in beneficios]}


def meses_de_examen(agente_dqn, S):
    ini = config["semillas"]["evaluacion_inicio"]
    n = config["semillas"]["episodios_evaluacion"]
    env_d, env_c = crear_entorno(config, discreto=True), crear_entorno(config, discreto=False)
    azar = AgenteAzar(env_d, semilla=ini)
    dqn = PoliticaDQN(agente_dqn)
    base = BaseStockDiscreto(env_c, S, config["acciones"]["niveles"])
    meses = []
    for k in range(n):
        m = {"semilla": ini + k,
             "azar": jugar_mes(env_d, azar, lambda a: env_d.action(a), ini + k),
             "dqn": jugar_mes(env_d, dqn, lambda a: env_d.action(a), ini + k),
             "base": jugar_mes(env_c, base, lambda a: a, ini + k)}
        # los tres han visto exactamente los mismos clientes
        assert np.allclose(np.array(m["azar"]["p"])[1:, 0], np.array(m["dqn"]["p"])[1:, 0])
        assert np.allclose(np.array(m["dqn"]["p"])[1:, 0], np.array(m["base"]["p"])[1:, 0])
        meses.append(m)
    huecos = np.array([sum(m["base"]["r"]) - sum(m["dqn"]["r"]) for m in meses])
    representativo = int(np.argmin(np.abs(huecos - huecos.mean())))
    return meses, representativo


# ------------------------------------------------------------------ montaje
def main():
    print("Leyendo resultados...")
    ref = referencias()
    datos = {
        "ref": ref,
        "niveles": config["acciones"]["niveles"],
        "tramos": config["tramos"],
        "escala_obs": config["dqn"]["escala_obs"],
        "escala_recompensa": config["dqn"]["escala_recompensa"],
        "dqn_ajustes": {k: config["dqn"][k] for k in ("neuronas", "gamma", "tasa_aprendizaje", "capacidad", "tamano_lote",
                                                      "pasos_antes_de_aprender", "pasos_entre_copias", "episodios")},
        "q_ajustes": config["q_learning"],
        "examen": {"q": por_semilla("q_evaluacion.csv"), "dqn2000": por_semilla("dqn_evaluacion.csv"),
                   "ddqn2000": por_semilla("ddqn_evaluacion.csv"), "dqn6000": por_semilla("dqn_6000m_evaluacion.csv")},
        "rejilla_base": rejilla_base_stock(),
        "barrido_ag": barrido("barrido_alfa_gamma.csv", "alfa", "gamma"),
        "barrido_eps": {"mes_minimo": sorted(csv("barrido_epsilon.csv").mes_minimo.unique().tolist()),
                        "valores": {str(m): [r(v, 1) for v in g.sort_values("semilla").beneficio_medio]
                                    for m, g in csv("barrido_epsilon.csv").groupby("mes_minimo")}},
        "barrido_dqn": barrido("barrido_dqn.csv", "tasa_aprendizaje", "pasos_entre_copias"),
        "ablacion": {v: [r(x, 1) for x in g.sort_values("semilla").beneficio_medio]
                     for v, g in csv("ablacion_dqn.csv").groupby("variante", sort=False)},
        "curvas": {"q": curva("q_entrenamiento.csv", 10), "dqn2000": curva("dqn_entrenamiento.csv", 20),
                   "ddqn2000": curva("ddqn_entrenamiento.csv", 20), "dqn6000": curva("dqn_6000m_entrenamiento.csv", 20)},
        "n_entrenamientos": int(sum(len(csv(f)) for f in ("barrido_q.csv", "barrido_alfa_gamma.csv", "barrido_epsilon.csv",
                                                           "barrido_dqn.csv", "ablacion_dqn.csv")) + 4 * len(SEMILLAS)),
        "n_configuraciones_base": int(len(csv("barrido_base_stock.csv"))),
    }

    print("Cargando las 5 redes DQN y las 5 libretas...")
    agentes = [cargar_dqn(s) for s in SEMILLAS]
    datos["dqn_pesos"] = [pesos_red(a) for a in agentes]
    datos["q_politicas"] = politicas_q()

    print("Jugando los 50 meses de examen con azar, DQN (semilla 0) y base-stock optimizado...")
    meses, representativo = meses_de_examen(agentes[0], ref["S_optimo"])
    datos["meses"] = meses
    datos["mes_representativo"] = representativo

    # Variante: "python scripts/generar_presentacion.py v2" usa el diseño nuevo (plantilla_presentacion_v2.html)
    variante = sys.argv[1] if len(sys.argv) > 1 and sys.argv[1] in ("v2",) else ""
    sufijo = f"_{variante}" if variante else ""
    plantilla = (Path(__file__).parent / f"plantilla_presentacion{sufijo}.html").read_text(encoding="utf-8")
    html = plantilla.replace("/*__DATOS__*/null", json.dumps(datos, separators=(",", ":"), ensure_ascii=False))
    salida = RAIZ / "presentacion" / f"index{sufijo}.html"
    salida.parent.mkdir(exist_ok=True)
    salida.write_text(html, encoding="utf-8")
    print(f"Guardada en {salida} ({salida.stat().st_size / 1e6:.1f} MB). Ábrela con doble clic en el navegador.")


if __name__ == "__main__":
    main()
