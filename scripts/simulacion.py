"""Genera el vídeo del proyecto (videos/simulacion.mp4) con los modelos y resultados REALES del repositorio.

Escenas:
  1. Título
  2. El problema (estado, acción, recompensa)
  3. El duelo: un mismo mes, los mismos clientes, tres formas de gestionar la tienda
     (azar, DQN entrenado y base-stock optimizado), día a día
  4. Cómo aprendió la IA (curvas de aprendizaje reales)
  5. El trabajo detrás (barridos de ajustes)
  6. Resultado final en el examen

Necesita haber ejecutado antes: run_baselines.py, optimizar_base_stock.py, entrenar_q.py, entrenar_dqn.py,
entrenar_dqn.py doble y entrenar_dqn.py 6000. Si algún archivo no existe, esa parte se salta o usa el más parecido.

Uso (desde la carpeta principal del repositorio):
    pip install imageio-ffmpeg==0.6.0      # solo la primera vez
    python scripts/simulacion.py
"""
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import imageio.v2 as imageio
import matplotlib

matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch
from matplotlib.patches import FancyBboxPatch, Rectangle

from rlstock.agente_dqn import AgenteDQN
from rlstock.baselines import AgenteAzar, BaseStockDiscreto
from rlstock.config import cargar_config, RAIZ
from rlstock.entorno import crear_entorno
from rlstock.entrenamiento_dqn import PoliticaDQN

# ---------------------------------------------------------------- estilo
FPS = 15
FONDO, PANEL, TEXTO, APAGADO = "#0e1117", "#161b22", "#e6edf3", "#8b949e"
C_AZAR, C_DQN, C_BASE, C_Q = "#8b949e", "#ff9f1c", "#4cc9f0", "#2ecc71"
ROJO, VERDE = "#ff5d5d", "#35d0a0"
NOMBRES = ["tienda", "distribuidor", "fábrica"]
CAPACIDAD_VISUAL = [150, 300, 300]          # stock con el que el depósito se ve lleno
LONGITUD_ENVIO = 4                          # días que tarda un envío (tienda y distribuidor)

config = cargar_config()
RES = RAIZ / "results"


# ---------------------------------------------------------------- datos
def leer(nombre):
    ruta = RES / nombre
    return pd.read_csv(ruta) if ruta.exists() else None


def cargar_dqn(nombre_modelo):
    hp = config["dqn"]
    env = crear_entorno(config, discreto=True)
    agente = AgenteDQN(env.observation_space.shape[0], env.action_space.n, hp["escala_obs"], hp["gamma"],
                       "cpu", 0, hp["neuronas"], hp["tasa_aprendizaje"], hp["escala_recompensa"])
    agente.red.load_state_dict(torch.load(RES / "models" / nombre_modelo))
    return PoliticaDQN(agente)


def jugar_mes(env, politica, traducir, semilla):
    """Juega un mes completo y apunta cada parte, cada pedido pedido y cada beneficio diario."""
    obs, _ = env.reset(seed=semilla)
    partes, pedidos, beneficios, fin = [obs], [], [], False
    while not fin:
        accion = politica.actuar(obs)
        pedidos.append(np.array(traducir(accion), dtype=float))
        obs, r, terminado, truncado, _ = env.step(accion)
        partes.append(obs)
        beneficios.append(r)
        fin = terminado or truncado
    return {"partes": np.array(partes), "pedidos": np.array(pedidos), "beneficios": np.array(beneficios)}


def preparar_duelo():
    """Elige el mes de examen más REPRESENTATIVO (el que más se parece a la diferencia media) y lo juega."""
    ini = config["semillas"]["evaluacion_inicio"]
    n = config["semillas"]["episodios_evaluacion"]
    modelo = "dqn_6000m_semilla0.pt" if (RES / "models" / "dqn_6000m_semilla0.pt").exists() else "dqn_semilla0.pt"
    etiqueta_dqn = "DQN · 6.000 meses de práctica" if "6000" in modelo else "DQN · 2.000 meses de práctica"
    dqn = cargar_dqn(modelo)

    mejor = pd.read_csv(RES / "barrido_base_stock.csv")
    mejor = mejor[mejor.variante == "discreto"].sort_values("beneficio_validacion").iloc[-1]
    S = [int(mejor.S_tienda), int(mejor.S_distribuidor), int(mejor.S_fabrica)]

    env_d, env_c = crear_entorno(config, discreto=True), crear_entorno(config, discreto=False)
    azar = AgenteAzar(env_d, semilla=ini)
    base = BaseStockDiscreto(env_c, S, config["acciones"]["niveles"])
    a_valores = lambda a: env_d.action(a)
    identidad = lambda a: a

    totales = []
    for k in range(n):
        t = [jugar_mes(env_d, dqn, a_valores, ini + k)["beneficios"].sum(),
             jugar_mes(env_c, base, identidad, ini + k)["beneficios"].sum()]
        totales.append(t)
    huecos = np.array([b - d for d, b in totales])
    k = int(np.argmin(np.abs(huecos - huecos.mean())))
    semilla = ini + k
    print(f"Mes elegido: {semilla} (diferencia base-stock - DQN = {huecos[k]:.0f}; media de los 50 meses = {huecos.mean():.0f})")

    datos = {
        "azar": jugar_mes(env_d, azar, a_valores, semilla),
        "dqn": jugar_mes(env_d, dqn, a_valores, semilla),
        "base": jugar_mes(env_c, base, identidad, semilla),
    }
    # Comprobación: los tres han visto exactamente los mismos clientes
    assert np.allclose(datos["azar"]["partes"][1:, 0], datos["dqn"]["partes"][1:, 0])
    assert np.allclose(datos["dqn"]["partes"][1:, 0], datos["base"]["partes"][1:, 0])
    info = {"semilla": semilla, "S": S, "etiqueta_dqn": etiqueta_dqn}
    return datos, info


# ---------------------------------------------------------------- utilidades de dibujo
def nueva_figura():
    return plt.figure(figsize=(16, 9), dpi=100, facecolor=FONDO)


def a_imagen(fig):
    fig.canvas.draw()
    imagen = np.asarray(fig.canvas.buffer_rgba())[..., :3].copy()
    plt.close(fig)
    return imagen


def lerp(a, b, s):
    return a + (b - a) * s


def color_nivel(relleno):
    """De rojo (casi vacío) a ámbar y a verde azulado (lleno)."""
    paradas = [(0.0, np.array([1.0, 0.36, 0.36])), (0.25, np.array([1.0, 0.72, 0.25])), (0.6, np.array([0.21, 0.82, 0.63]))]
    x = float(np.clip(relleno, 0, 0.6))
    for (x0, c0), (x1, c1) in zip(paradas, paradas[1:]):
        if x <= x1:
            return tuple(lerp(c0, c1, (x - x0) / (x1 - x0)))
    return tuple(paradas[-1][1])


def eje_vacio(fig, caja):
    ax = fig.add_axes(caja)
    ax.set_facecolor(FONDO)
    ax.axis("off")
    return ax


# ---------------------------------------------------------------- escena: duelo
def dibujar_columna(ax, nombre, subtitulo, color, d, dia, s, ocupado_ya_visto):
    """Una columna: la cadena (fábrica -> distribuidor -> tienda -> clientes) con camiones en marcha."""
    partes, pedidos, benef = d["partes"], d["pedidos"], d["beneficios"]
    fin = dia >= 30
    d0 = min(dia, 29)
    p0, p1 = partes[min(dia, 30)], partes[min(dia + 1, 30)]
    stock = lerp(p0[2:5], p1[2:5], 0.0 if fin else s)

    ax.set_xlim(0, 400)
    ax.set_ylim(400, 0)
    ax.add_patch(FancyBboxPatch((4, 4), 392, 392, boxstyle="round,pad=0,rounding_size=14",
                                facecolor=PANEL, edgecolor=color, linewidth=2))
    ax.text(200, 26, nombre, ha="center", va="center", color=color, fontsize=17, fontweight="bold")
    ax.text(200, 46, subtitulo, ha="center", va="center", color=APAGADO, fontsize=10)

    # posiciones verticales de los tres depósitos (arriba: fábrica; abajo: tienda)
    y_dep = {2: 88, 1: 180, 0: 272}            # índice de stock: fábrica 2, distribuidor 1, tienda 0
    alto = 34
    texto_proveedor = "Proveedor  ▼  (envía al instante)" if fin else f"Proveedor  ▼  la fábrica pide {pedidos[d0][2]:.0f} (llega al instante)"
    ax.text(200, 68, texto_proveedor, ha="center", va="center", color=APAGADO, fontsize=9)

    for i in (2, 1, 0):
        y = y_dep[i]
        lleno = min(stock[i] / CAPACIDAD_VISUAL[i], 1.0)
        ax.add_patch(Rectangle((120, y), 160, alto, facecolor=FONDO, edgecolor=APAGADO, linewidth=1.2))
        ax.add_patch(Rectangle((120, y), 160 * lleno, alto, facecolor=color_nivel(lleno), alpha=0.9))
        ax.text(200, y + alto / 2, f"{stock[i]:.0f}", ha="center", va="center", color="white",
                fontsize=14, fontweight="bold")
        ax.text(112, y + alto / 2, NOMBRES[i], ha="right", va="center", color=TEXTO, fontsize=11)

    # camiones: enlaces fábrica -> distribuidor (pipeline en partes[9:13]) y distribuidor -> tienda (partes[5:9])
    enlaces = [(5, y_dep[1] + alto, y_dep[0]), (9, y_dep[2] + alto, y_dep[1])]    # (donde empieza en el parte, y salida, y llegada)
    for ini_parte, y_sal, y_lleg in enlaces:
        ax.plot([200, 200], [y_sal, y_lleg], color=APAGADO, linewidth=1.2, linestyle=(0, (3, 3)))
        ax.annotate("", xy=(200, y_lleg), xytext=(200, y_lleg - 8),
                    arrowprops=dict(arrowstyle="-|>", color=APAGADO, lw=1.2))
        camiones = []
        if not fin:
            for k in range(LONGITUD_ENVIO):                       # los que ya iban de camino
                cantidad = p0[ini_parte + k]
                if cantidad > 0.5:
                    camiones.append((lerp((LONGITUD_ENVIO - 1 - k) / LONGITUD_ENVIO,
                                          (LONGITUD_ENVIO - k) / LONGITUD_ENVIO, s), cantidad))
            nuevo = p1[ini_parte + LONGITUD_ENVIO - 1]            # el que sale hoy (lo realmente enviado)
            if nuevo > 0.5:
                camiones.append((lerp(0.0, 1 / LONGITUD_ENVIO, s), nuevo))
        for pos, cantidad in camiones:
            if pos >= 0.98:                                        # ya ha llegado
                continue
            y = y_sal + (y_lleg - y_sal) * pos
            ax.add_patch(FancyBboxPatch((187, y - 6), 26, 12, boxstyle="round,pad=0,rounding_size=3",
                                        facecolor=color, edgecolor="none", alpha=0.95))
            ax.text(200, y, f"{cantidad:.0f}", ha="center", va="center", color="#0e1117",
                    fontsize=8, fontweight="bold")

    # lo que pide hoy cada eslabón (el pedido que decide el agente), junto a la flecha por la que llega
    if not fin:
        ped = pedidos[d0]
        ax.text(292, y_dep[2] + alto + 30, f"distrib. pide {ped[1]:.0f}", ha="left", va="center", color=TEXTO, fontsize=9.5)
        ax.text(292, y_dep[1] + alto + 30, f"tienda pide {ped[0]:.0f}", ha="left", va="center", color=TEXTO, fontsize=9.5)

    # clientes
    demanda = p1[0] if not fin and s > 0.5 else (p0[0] if dia > 0 else 0)
    sin_atender = p1[1] if not fin and s > 0.5 else p0[1]
    if dia == 0 and s <= 0.5:
        demanda, sin_atender = 0, 0
    ax.add_patch(FancyBboxPatch((120, 318), 160, 30, boxstyle="round,pad=0,rounding_size=6",
                                facecolor=FONDO, edgecolor=APAGADO, linewidth=1.2))
    ax.text(200, 333, f"clientes piden {demanda:.0f}", ha="center", va="center", color=TEXTO, fontsize=11)
    ax.text(200, 362, f"sin atender: {sin_atender:.0f}", ha="center", va="center",
            color=ROJO if sin_atender > 0.5 else VERDE, fontsize=11, fontweight="bold")

    acumulado = benef[:dia].sum() + (0 if fin else s * benef[d0])
    ax.text(200, 384, f"beneficio acumulado  {acumulado:,.0f}".replace(",", "."), ha="center", va="center",
            color=color, fontsize=13, fontweight="bold")


def dibujar_carrera(fig, datos, tiempo, colores, etiquetas):
    ax = fig.add_axes([0.07, 0.07, 0.88, 0.25])
    ax.set_facecolor(PANEL)
    for lado in ax.spines.values():
        lado.set_color(APAGADO)
    ax.tick_params(colors=APAGADO, labelsize=10)
    ax.set_xlim(0, 30)
    maximo = max(np.cumsum(d["beneficios"])[-1] for d in datos.values())
    minimo = min(0, min(np.cumsum(d["beneficios"]).min() for d in datos.values()))
    ax.set_ylim(minimo - 30, maximo * 1.12)
    ax.set_xlabel("día del mes", color=APAGADO, fontsize=10)
    ax.set_title("Beneficio acumulado del mes", color=TEXTO, fontsize=12, loc="left")
    ax.grid(color=FONDO, linewidth=1)
    for clave in datos:
        cum = np.concatenate([[0], np.cumsum(datos[clave]["beneficios"])])
        dia = int(tiempo)
        xs = list(range(dia + 1))
        ys = list(cum[: dia + 1])
        if dia < 30:
            xs.append(tiempo)
            ys.append(lerp(cum[dia], cum[dia + 1], tiempo - dia))
        ax.plot(xs, ys, color=colores[clave], linewidth=2.6, label=etiquetas[clave])
        ax.plot(xs[-1], ys[-1], "o", color=colores[clave], markersize=8)
    ax.legend(loc="upper left", facecolor=PANEL, edgecolor=APAGADO, labelcolor=TEXTO, fontsize=10)


def escena_duelo(datos, info):
    colores = {"azar": C_AZAR, "dqn": C_DQN, "base": C_BASE}
    etiquetas = {"azar": "Azar", "dqn": "DQN", "base": "Base-stock optimizado"}
    cajas = [[0.02, 0.37, 0.30, 0.50], [0.35, 0.37, 0.30, 0.50], [0.68, 0.37, 0.30, 0.50]]
    cuadros_por_dia = 10
    for cuadro in range(30 * cuadros_por_dia + 1):
        tiempo = min(cuadro / cuadros_por_dia, 30.0)
        dia, s = int(tiempo), tiempo - int(tiempo)
        fig = nueva_figura()
        fig.text(0.02, 0.95, "UN MISMO MES, TRES FORMAS DE GESTIONAR LA TIENDA", color=TEXTO, fontsize=21, fontweight="bold")
        fig.text(0.02, 0.915, f"Mes de examen {info['semilla']} (el más representativo) · mismos clientes para los tres · "
                 f"día {min(dia + 1, 30)} de 30", color=APAGADO, fontsize=12)
        for caja, clave, nombre, sub in zip(
                cajas, ["azar", "dqn", "base"],
                ["AZAR", "DQN", "BASE-STOCK ÓPTIMO"],
                ["pide cantidades al azar", info["etiqueta_dqn"], f"regla clásica con S = {tuple(info['S'])}"]):
            ax = eje_vacio(fig, caja)
            dibujar_columna(ax, nombre, sub, colores[clave], datos[clave], dia, s, True)
        dibujar_carrera(fig, datos, tiempo, colores, etiquetas)
        yield a_imagen(fig)
    # pausa final con el marcador
    ultimo = a_imagen(_ultimo_cuadro(datos, info, colores, etiquetas, cajas))
    for _ in range(FPS * 3):
        yield ultimo


def _ultimo_cuadro(datos, info, colores, etiquetas, cajas):
    fig = nueva_figura()
    fig.text(0.02, 0.95, "UN MISMO MES, TRES FORMAS DE GESTIONAR LA TIENDA", color=TEXTO, fontsize=21, fontweight="bold")
    totales = {k: d["beneficios"].sum() for k, d in datos.items()}
    fig.text(0.02, 0.915, "Final del mes · beneficio total:  azar {:,.0f}  ·  DQN {:,.0f}  ·  base-stock {:,.0f}".format(
        totales["azar"], totales["dqn"], totales["base"]).replace(",", "."), color=APAGADO, fontsize=12)
    for caja, clave, nombre, sub in zip(
            cajas, ["azar", "dqn", "base"], ["AZAR", "DQN", "BASE-STOCK ÓPTIMO"],
            ["pide cantidades al azar", info["etiqueta_dqn"], f"regla clásica con S = {tuple(info['S'])}"]):
        dibujar_columna(eje_vacio(fig, caja), nombre, sub, colores[clave], datos[clave], 30, 0.0, True)
    dibujar_carrera(fig, datos, 30.0, colores, etiquetas)
    return fig


# ---------------------------------------------------------------- escenas estáticas
def texto_central(fig, y, texto, tam, color=TEXTO, peso="normal", ha="center", x=0.5):
    fig.text(x, y, texto, color=color, fontsize=tam, fontweight=peso, ha=ha, va="center")


def escena_titulo(segundos=3.5):
    fig = nueva_figura()
    texto_central(fig, 0.62, "Gestión de inventario", 46, TEXTO, "bold")
    texto_central(fig, 0.53, "con aprendizaje por refuerzo", 34, C_DQN, "bold")
    texto_central(fig, 0.40, "Q-learning y DQN frente a la regla clásica base-stock", 18, APAGADO)
    texto_central(fig, 0.12, "Eduardo Rosales Finelli · Introducción a la Inteligencia Artificial · UMH", 14, APAGADO)
    cuadro = a_imagen(fig)
    for _ in range(int(FPS * segundos)):
        yield cuadro


def escena_problema(segundos=7.0):
    fig = nueva_figura()
    texto_central(fig, 0.91, "El problema: reponer el stock de una tienda cada día", 28, TEXTO, "bold")
    texto_central(fig, 0.84, "Cadena de tres eslabones, entregas que tardan 4 días y clientes que no esperan", 15, APAGADO)
    bloques = [
        (0.18, C_BASE, "ESTADO", "15 números cada mañana",
         ["demanda de ayer", "clientes sin atender", "stock de tienda, distribuidor y fábrica",
          "8 pedidos que vienen de camino", "día del mes"]),
        (0.50, C_DQN, "ACCIÓN", "125 pedidos posibles",
         ["cada eslabón pide 0, 10, 20, 40 u 80", "5 × 5 × 5 = 125 combinaciones", "el agente elige una cada día"]),
        (0.82, C_Q, "RECOMPENSA", "el beneficio del día",
         ["lo que se vende", "menos el coste de pedir", "menos el de tener stock parado",
          "menos el de dejar clientes sin atender"]),
    ]
    for x, color, titulo, sub, lineas in bloques:
        fig.patches.append(FancyBboxPatch((x - 0.14, 0.18), 0.28, 0.58, boxstyle="round,pad=0,rounding_size=0.02",
                                          transform=fig.transFigure, facecolor=PANEL, edgecolor=color, linewidth=2.5))
        texto_central(fig, 0.69, titulo, 24, color, "bold", x=x)
        texto_central(fig, 0.63, sub, 14, TEXTO, "bold", x=x)
        for i, l in enumerate(lineas):
            texto_central(fig, 0.54 - i * 0.07, l, 12.5, APAGADO, x=x)
    texto_central(fig, 0.09, "Un mes son 30 días: el agente decide 30 veces y se le mide por el beneficio total", 15, TEXTO)
    cuadro = a_imagen(fig)
    for _ in range(int(FPS * segundos)):
        yield cuadro


# ---------------------------------------------------------------- escena: curvas de aprendizaje
def referencias():
    """Medias de examen de los puntos de comparación."""
    base = leer("baselines.csv")
    opt = leer("base_stock_optimo.csv")
    ref = {"azar": base[base.agente == "azar_125"].beneficio.mean(),
           "mano": base[base.agente == "base_stock"].beneficio.mean(),
           "optimo": opt[opt.agente == "base_stock_optimo_discreto"].beneficio.mean()}
    return ref


def suavizar(df, ventana=100):
    return df.groupby("episodio").beneficio.mean().rolling(ventana, min_periods=1).mean()


def escena_curvas(segundos=9.0):
    ref = referencias()
    q = suavizar(leer("q_entrenamiento.csv"))
    nombre_dqn = "dqn_6000m_entrenamiento.csv" if (RES / "dqn_6000m_entrenamiento.csv").exists() else "dqn_entrenamiento.csv"
    dqn = suavizar(leer(nombre_dqn))
    meses_dqn = len(dqn)
    total = int(FPS * segundos)
    for cuadro in range(total + 1):
        frac = (cuadro / total) ** 0.8
        fig = nueva_figura()
        texto_central(fig, 0.93, "Así aprendió la IA: de pedir al azar a gestionar la tienda", 26, TEXTO, "bold")
        texto_central(fig, 0.885, "Beneficio por mes durante el entrenamiento (media de 5 semillas, suavizada). "
                      "Entrena explorando un 5 % de los días, por eso queda algo por debajo del examen.", 11.5, APAGADO)
        ax = fig.add_axes([0.07, 0.10, 0.86, 0.72])
        ax.set_facecolor(PANEL)
        for lado in ax.spines.values():
            lado.set_color(APAGADO)
        ax.tick_params(colors=APAGADO, labelsize=11)
        ax.set_xlim(0, meses_dqn)
        ax.set_ylim(300, 960)
        ax.set_xlabel("meses de práctica", color=APAGADO, fontsize=12)
        ax.set_ylabel("beneficio por mes", color=APAGADO, fontsize=12)
        ax.grid(color=FONDO)
        for valor, color, texto in ((ref["azar"], C_AZAR, "azar"), (ref["mano"], "#c9d1d9", "base-stock a mano"),
                                    (ref["optimo"], C_BASE, "base-stock optimizado")):
            ax.axhline(valor, color=color, linestyle="--", linewidth=1.8)
            ax.text(meses_dqn * 0.995, valor + 8, f"{texto} ({valor:.0f})", color=color, ha="right", fontsize=11)
        hasta = max(2, int(frac * meses_dqn))
        for serie, color, etiqueta in ((q, C_Q, "Q-learning (tabla)"), (dqn, C_DQN, "DQN (red neuronal)")):
            xs = serie.index[: min(hasta, len(serie))]
            ax.plot(xs, serie.loc[xs], color=color, linewidth=3, label=etiqueta)
            ax.plot(xs[-1], serie.loc[xs[-1]], "o", color=color, markersize=9)
            ax.text(xs[-1], serie.loc[xs[-1]] - 28, f"{serie.loc[xs[-1]]:.0f}", color=color, ha="center", fontsize=12, fontweight="bold")
        ax.legend(loc="lower right", facecolor=PANEL, edgecolor=APAGADO, labelcolor=TEXTO, fontsize=12)
        yield a_imagen(fig)
    for _ in range(FPS * 2):
        yield None


# ---------------------------------------------------------------- escena: el trabajo detrás
def escena_trabajo(segundos=9.0):
    ag = leer("barrido_alfa_gamma.csv")
    bd = leer("barrido_dqn.csv")
    ab = leer("ablacion_dqn.csv")
    # entrenamientos reales contados de los archivos de resultados
    n_barridos = sum(len(x) for x in (leer("barrido_q.csv"), ag, leer("barrido_epsilon.csv"), bd, ab) if x is not None)
    n_semillas = sum(leer(f)["semilla"].nunique() for f in
                     ("q_evaluacion.csv", "dqn_evaluacion.csv", "ddqn_evaluacion.csv", "dqn_6000m_evaluacion.csv")
                     if leer(f) is not None)
    n_base = len(leer("barrido_base_stock.csv"))
    fig = nueva_figura()
    texto_central(fig, 0.93, "El trabajo detrás: probar de verdad, no elegir a ojo", 28, TEXTO, "bold")
    texto_central(fig, 0.875, f"{n_barridos + n_semillas} entrenamientos de IA · {n_base} configuraciones de base-stock evaluadas · "
                  "semillas separadas para entrenar, ajustar y examinar", 14, APAGADO)

    def mapa(caja, tabla, titulo, xlabel, ylabel):
        ax = fig.add_axes(caja)
        ax.set_facecolor(PANEL)
        im = ax.imshow(tabla.values, cmap="viridis", aspect="auto")
        ax.set_xticks(range(len(tabla.columns)), [str(c) for c in tabla.columns], color=APAGADO, fontsize=9)
        ax.set_yticks(range(len(tabla.index)), [str(c) for c in tabla.index], color=APAGADO, fontsize=9)
        ax.set_title(titulo, color=TEXTO, fontsize=13)
        ax.set_xlabel(xlabel, color=APAGADO, fontsize=10)
        ax.set_ylabel(ylabel, color=APAGADO, fontsize=10)
        for i in range(tabla.shape[0]):
            for j in range(tabla.shape[1]):
                v = tabla.values[i, j]
                ax.text(j, i, f"{v:.0f}", ha="center", va="center", fontsize=9,
                        color="white" if v < np.nanmean(tabla.values) else "black")

    mapa([0.06, 0.16, 0.27, 0.62],
         ag.pivot_table(index="alfa", columns="gamma", values="beneficio_medio"),
         "Q-learning: α × γ", "γ (cuánto mira al futuro)", "α (tamaño del pasito)")
    mapa([0.38, 0.16, 0.27, 0.62],
         bd.pivot_table(index="tasa_aprendizaje", columns="pasos_entre_copias", values="beneficio_medio"),
         "DQN: tasa de aprendizaje × renovación", "días entre copias de la red objetivo", "tasa de aprendizaje")
    ax = fig.add_axes([0.71, 0.16, 0.26, 0.62])
    ax.set_facecolor(PANEL)
    for lado in ax.spines.values():
        lado.set_color(APAGADO)
    if ab is not None:
        r = ab.groupby("variante", sort=False).beneficio_medio.agg(["mean", "std"])
        etiquetas = {"base": "base", "n_pasos_5": "5 pasos", "gamma_099": "γ=0.99", "posicion": "+posición",
                     "entrenar_6000": "6000 meses"}
        ax.barh([etiquetas.get(i, i) for i in r.index], r["mean"], xerr=r["std"], color=C_DQN, ecolor=TEXTO)
        ax.invert_yaxis()
        ax.set_xlim(600, 960)
        ax.set_title("Mejoras probadas al DQN", color=TEXTO, fontsize=13)
        ax.tick_params(colors=APAGADO, labelsize=10)
        ax.axvline(referencias()["optimo"], color=C_BASE, linestyle="--")
    else:
        ax.axis("off")
        ax.text(0.5, 0.5, "(falta ablacion_dqn.csv)", color=APAGADO, ha="center", transform=ax.transAxes)
    texto_central(fig, 0.06, "Barridos de ajustes de la tabla y de la red + cinco mejoras probadas, siempre con varias semillas, para no fiarse de la suerte", 14, TEXTO)
    cuadro = a_imagen(fig)
    for _ in range(int(FPS * segundos)):
        yield cuadro


# ---------------------------------------------------------------- escena: resultado final
def resultado_final():
    ref = referencias()
    barras = []                                    # (etiqueta, media, error, color)
    base = leer("baselines.csv")
    barras.append(("Azar\n(125 pedidos)", ref["azar"], base[base.agente == "azar_125"].beneficio.std(), C_AZAR))
    barras.append(("Base-stock\na mano", ref["mano"], base[base.agente == "base_stock"].beneficio.std(), "#c9d1d9"))

    def por_semilla(nombre):
        df = leer(nombre)
        if df is None:
            return None
        m = df.groupby("semilla").beneficio.mean()
        return m.mean(), m.std()

    for nombre, etiqueta, color in (("q_evaluacion.csv", "Q-learning\n(tabla)", C_Q),
                                    ("dqn_evaluacion.csv", "DQN\n2.000 meses", C_DQN),
                                    ("ddqn_evaluacion.csv", "Double DQN\n2.000 meses", "#ffc971"),
                                    ("dqn_6000m_evaluacion.csv", "DQN\n6.000 meses", "#ff7b00")):
        r = por_semilla(nombre)
        if r:
            barras.append((etiqueta, r[0], r[1], color))
    opt = leer("base_stock_optimo.csv")
    opt = opt[opt.agente == "base_stock_optimo_discreto"].beneficio
    barras.append(("Base-stock\noptimizado", opt.mean(), opt.std(), C_BASE))
    return barras


def escena_final(segundos_final=7.0):
    barras = resultado_final()
    por_barra = 11
    total = por_barra * len(barras)
    mejor_ia = max(b[1] for b in barras if "DQN" in b[0] or "Q-learning" in b[0])
    optimo = barras[-1][1]
    for cuadro in range(total + int(FPS * segundos_final)):
        visibles = min(len(barras), cuadro // por_barra + 1)
        fig = nueva_figura()
        texto_central(fig, 0.93, "Resultado final en el examen (50 meses que nunca vio)", 28, TEXTO, "bold")
        texto_central(fig, 0.885, "Beneficio medio por mes · barras de error = desviación entre semillas (IA) o entre meses (reglas)", 12, APAGADO)
        ax = fig.add_axes([0.07, 0.17, 0.88, 0.64])
        ax.set_facecolor(PANEL)
        for lado in ax.spines.values():
            lado.set_color(APAGADO)
        ax.tick_params(colors=APAGADO, labelsize=11)
        ax.set_ylim(0, 1020)
        ax.grid(axis="y", color=FONDO)
        ax.set_axisbelow(True)
        for i, (et, media, err, color) in enumerate(barras):
            if i >= visibles:
                break
            crecer = 1.0 if (i < visibles - 1 or cuadro >= total) else min(1.0, ((cuadro % por_barra) + 1) / (por_barra * 0.6))
            ax.bar(i, media * crecer, color=color, width=0.62)
            if crecer >= 1.0:
                ax.errorbar(i, media, yerr=err, color=TEXTO, capsize=6, linewidth=1.8)
                ax.text(i, media + err + 14, f"{media:.0f}", ha="center", color=TEXTO, fontsize=15, fontweight="bold")
        ax.set_xticks(range(len(barras)), [b[0] for b in barras], color=TEXTO, fontsize=11)
        if visibles == len(barras) and cuadro >= total:
            hueco = (optimo - mejor_ia) / optimo * 100
            texto_central(fig, 0.075, f"La IA aprende sola, sin que nadie le diga la regla, y queda a un {hueco:.0f} % "
                          "de la política óptima ajustada.", 16, TEXTO, "bold")
            texto_central(fig, 0.035, "Lo que no consigue: la inversión de llenar el distribuidor (ver diagnóstico). "
                          "Lo contamos tal cual en la memoria.", 12, APAGADO)
        yield a_imagen(fig)


# ---------------------------------------------------------------- montaje
def mezclar(a, b, alfa):
    return (a.astype(np.float32) * (1 - alfa) + b.astype(np.float32) * alfa).astype(np.uint8)


def escribir(salida, escenas, cuadros_fundido=8):
    (RAIZ / "videos").mkdir(exist_ok=True)
    total = 0
    with imageio.get_writer(str(salida), fps=FPS, codec="libx264", quality=8, macro_block_size=1,
                            pixelformat="yuv420p") as w:
        previo = None
        for escena in escenas:
            it = iter(escena)
            primero = next(it)
            if previo is not None:
                for k in range(1, cuadros_fundido + 1):
                    w.append_data(mezclar(previo, primero, k / (cuadros_fundido + 1)))
            w.append_data(primero)
            ultimo, total = primero, total + 1
            for cuadro in it:
                if cuadro is None:                      # None = repetir el último cuadro
                    cuadro = ultimo
                w.append_data(cuadro)
                ultimo, total = cuadro, total + 1
            previo = ultimo
            print(f"  escena terminada ({total} cuadros, {total / FPS:.0f} s)", flush=True)


if __name__ == "__main__":
    print("Preparando el duelo (juega los 50 meses de examen para elegir el más representativo)...")
    datos, info = preparar_duelo()
    salida = RAIZ / "videos" / "simulacion.mp4"
    print("Dibujando el vídeo (puede tardar unos minutos)...")
    escribir(salida, [escena_titulo(), escena_problema(), escena_duelo(datos, info),
                      escena_curvas(), escena_trabajo(), escena_final()])
    print("Vídeo guardado en", salida)
