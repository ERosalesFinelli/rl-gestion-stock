# Gestión de stock con aprendizaje por refuerzo

Proyecto de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autor: Eduardo Rosales Finelli.

Un agente aprende a decidir **cuánto pedir cada día** en una cadena de suministro (materias primas → fábrica → distribuidor → tienda)
con demanda aleatoria. Se comparan dos métodos programados desde cero (**Q-learning con tabla** y **DQN**, con la variante **Double DQN**)
con dos referencias (**agente al azar** y **regla base-stock**, esta última optimizada).

- Entorno: [`gym-invmgmt`](https://pypi.org/project/gym-invmgmt/) (`GymInvMgmt/Serial-v0`), compatible con Gymnasium. No se ha programado ningún entorno propio.
- Hardware: portátil con Core i9-14900HX (≈ 8.300 pasos/s medidos). Todos los entrenamientos de los resultados se hicieron en **CPU**, repartidos en procesos
  (la red es pequeña y el cuello de botella es el simulador). `scripts/prueba_dqn.py` compara CPU y GPU (CUDA): con 300 meses de entrenamiento tardó **16 s en CPU y 17 s en GPU**, es decir, la GPU no acelera (red pequeña, el cuello de botella es el simulador). Es una sola medida, en una sola máquina.

## Resultado en una línea

La mejor IA (**DQN con 6.000 meses de entrenamiento**) gana **885** por mes en el examen, casi el doble que el azar (485) y el **97 %** de lo que gana un experto base-stock bien ajustado (915).

## Estado del proyecto

| Parte | Estado |
|---|---|
| Estructura del repositorio y configuración | hecho |
| Baselines (azar y base-stock) | hecho |
| Q-learning con tabla (5 semillas, evaluación voraz aparte) | hecho |
| Barrido del Q-learning en tres rondas (α–ε, α–γ, ritmo de ε) | hecho |
| DQN (red, almacén de recuerdos, red objetivo) y su barrido | hecho |
| Double DQN | hecho |
| Base-stock optimizado (686 combinaciones) | hecho |
| Diagnóstico (DQN frente a base-stock) y ablación de mejoras | hecho |
| DQN con 6.000 meses | hecho |
| Presentación interactiva y vídeos | hecho |
| Comparación CPU frente a GPU (`prueba_dqn.py`) | hecho (16 s en CPU y 17 s en GPU, 300 meses) |
| Memoria (6 páginas) | en curso |

## Instalación (Windows, Python 3.12)

```powershell
git clone https://github.com/ERosalesFinelli/rl-gestion-stock.git
cd rl-gestion-stock
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

`requirements.txt` incluye PyTorch. Para tarjetas NVIDIA RTX 50 (Blackwell) hace falta la versión con CUDA 12.8:

```powershell
pip install torch==2.11.0 --index-url https://download.pytorch.org/whl/cu128
python scripts/comprobar_gpu.py       # dice si Python ve la tarjeta gráfica
```

## Cómo reproducir los experimentos

Todos los ajustes (semillas, niveles de pedido, hiperparámetros) están en `configs/base.yaml`, no dentro del código.
Se ejecutan **desde la carpeta principal** del repositorio, en este orden:

```powershell
# 0) Comprobaciones
python scripts/comprobar_entorno.py   # comprueba la instalación y mide la velocidad
python tests/test_entorno.py          # pruebas rápidas (también test_discretizador, test_agente_q,
python tests/test_agente_dqn.py       #  test_almacen, test_red_q)

# 1) Referencias
python scripts/run_baselines.py       # azar y base-stock a mano            -> results/baselines.csv
python scripts/optimizar_base_stock.py # busca los mejores niveles (686 combinaciones) -> results/barrido_base_stock.csv, base_stock_optimo.csv

# 2) Q-learning con tabla
python scripts/barrido_q.py           # α frente a ε                        -> results/barrido_q.csv
python scripts/barrido_alfa_gamma.py  # ronda 1: α frente a γ               -> results/barrido_alfa_gamma.csv
python scripts/barrido_epsilon.py     # ronda 2: ritmo de bajada de ε       -> results/barrido_epsilon.csv
python scripts/entrenar_q.py          # entrenamiento final + examen        -> results/q_*.csv y results/models/

# 3) DQN
python scripts/barrido_dqn.py         # tasa de aprendizaje x copias de la red objetivo (250 entrenamientos) -> results/barrido_dqn.csv
python scripts/entrenar_dqn.py        # DQN normal (2.000 meses)            -> results/dqn_*.csv
python scripts/entrenar_dqn.py doble  # Double DQN                          -> results/ddqn_*.csv
python scripts/entrenar_dqn.py 6000   # DQN con 6.000 meses                 -> results/dqn_6000m_*.csv
python scripts/ablacion_dqn.py        # prueba de mejoras (10 semillas cada una) -> results/ablacion_dqn.csv
python scripts/diagnostico.py         # qué hace distinto el DQN frente al base-stock -> results/diagnostico.csv

# 4) Gráficas, presentación y vídeos
python scripts/graficas_q.py          # curva de aprendizaje y mapa del barrido inicial
python scripts/grafica_alfa_gamma.py  # mapa de la ronda 1
python scripts/grafica_epsilon.py     # ronda 2 (ritmo de ε)
python scripts/grafica_barrido_dqn.py # mapa del barrido del DQN
python scripts/generar_presentacion.py # presentación interactiva -> presentacion/index.html
python scripts/simulacion.py          # vídeo del proyecto -> videos/simulacion.mp4
```

Las semillas son fijas: reejecutar un script da exactamente los mismos números guardados.
Para **elegir ajustes** se usan semillas de **validación** (2000+); el resultado final se mide con las semillas de **examen** (1000–1049),
que nunca se usan para elegir nada. En el examen la exploración está apagada (ε = 0) y el agente no aprende.

## Estructura

```
configs/         ajustes de los experimentos (base.yaml)
src/rlstock/     código: entorno, baselines, evaluación, discretizador, agente Q, red, almacén de recuerdos, agente DQN y entrenamientos
scripts/         programas que se ejecutan: baselines, barridos, entrenamientos, diagnóstico, gráficas, presentación
tests/           pruebas rápidas
results/         resultados en crudo (CSV) de todo lo que aparece en la memoria
results/models/  modelos entrenados (libretas .npy y redes .pt; menos de 50 MB en total)
results/figures/ gráficas
presentacion/    presentación interactiva (index.html, un solo archivo que funciona sin internet)
videos/          vídeos del agente en acción
```

## Formulación como MDP (resumen)

- **Estado:** 15 números (demanda de ayer, pedidos sin atender, stock de cada almacén, 8 pedidos en camino, día del mes y multiplicador de la demanda).
  Para la tabla se agrupan en tramos; la red los recibe divididos por una escala (`escala_obs`).
- **Acciones:** 3 pedidos (tienda, distribuidor, fábrica), cada uno con 5 niveles (`[0, 10, 20, 40, 80]`) → 125 acciones.
- **Recompensa:** beneficio de cada día. **γ** = 0,9 (elegido en el barrido del Q-learning y mantenido en la DQN; con 0,99 la DQN empeora mucho).
- **Final:** 30 días, truncamiento por tiempo (no es estado terminal).

## Métodos

- **Q-learning con tabla** (`agente_q.py`): 625 situaciones × 125 pedidos; α = 0,5, γ = 0,9, ε de 1 a 0,05 (multiplicador 0,999), 3.000 meses.
- **DQN** (`red_q.py`, `almacen.py`, `agente_dqn.py`): red de 15 → 128 → 128 → 125 (34.685 pesos), almacén de 50.000 recuerdos, lotes de 64,
  red objetivo renovada cada 500 días, tasa de aprendizaje 0,0003, 2.000 meses (6.000 en la mejor versión).
- **Double DQN:** la red actual elige el mejor pedido de mañana y la red objetivo le pone la nota (`doble: true`).

## Resultados

Beneficio medio por mes de 30 días, evaluación voraz (ε = 0) en 50 meses de examen (semillas 1000–1049).
La desviación es entre las 5 semillas de entrenamiento, salvo en las referencias, donde es entre meses.

| Agente | Beneficio medio | Desviación | Frente al base-stock opt. |
|---|---|---|---|
| Azar (125 acciones) | 485 | ≈ 133 (entre meses) | 53 % |
| Base-stock a mano (200, 100, 100) | 857 | ≈ 21 (entre meses) | 94 % |
| Q-learning con tabla (3.000 meses) | 860 | ± 11 | 94 % |
| DQN, 2.000 meses | 858 | ± 18 | 94 % |
| Double DQN, 2.000 meses | 854 | ± 26 | 93 % |
| **DQN, 6.000 meses** | **885** | **± 6** | **97 %** |
| Base-stock optimizado (125, 280, 20) | 915 | ≈ 15 (entre meses) | 100 % |

(El azar con pedidos continuos, no de 5 niveles, da ≈ −30.390.)

### Qué se ha encontrado

1. **El Q-learning y la DQN igualan al base-stock a mano**, y la libreta ya es muy estable entre semillas.
2. **El base-stock a mano estaba mal ajustado.** Al optimizarlo (7 × 7 × 7 combinaciones, validación) sube de 857 a **915**. Frente a ese experto, las IA aún no llegan.
3. **Double DQN no mejora** a la DQN normal en este problema (854 ± 26 frente a 858 ± 18; la diferencia está dentro del ruido).
4. **Ablación de la DQN** (10 semillas, validación): retornos a 5 pasos 849, añadir la posición 863, γ = 0,99 → 679 (empeora mucho), 6.000 meses → 879 (la base da 871).
   Lo único que ayudó fue **entrenar más**.
5. **Diagnóstico** (una sola semilla, por tanto solo una hipótesis): la DQN deja más pedidos sin servir y mantiene poco stock en el distribuidor (≈ 23 frente a ≈ 61 del base-stock).

### Barrido de hiperparámetros del Q-learning

Siempre con semillas de **validación** (2000–2049), distintas de las del examen:

1. **α × bajada de ε** (γ = 0,99; 5 semillas). Mejor: ≈ 818.
2. **α × γ** (ε fijo; 10 semillas, `results/barrido_alfa_gamma.csv`). Mejor: **α = 0,5 y γ = 0,9** (≈ 850). Un pasito grande solo funciona con γ bajo
   (α = 0,5 con γ = 0,995 da ≈ 694): con pedidos que tardan 4 días, mirar ≈ 10 días hacia delante basta.
3. **Ritmo de bajada de ε** (10 semillas, `results/barrido_epsilon.csv`). Todos entre 842 y 869: importa poco, y la diferencia cae dentro del ruido.

### Barrido de hiperparámetros de la DQN

25 combinaciones (tasa de aprendizaje × días entre copias de la red objetivo) × 10 semillas = 250 entrenamientos, en validación (`results/barrido_dqn.csv`).
Hay una zona plana (tasas de 0,0001 a 0,003, casi todo entre 845 y 871); con 0,01 el entrenamiento se desestabiliza.
Se eligió tasa 0,0003 y copia cada 500 días, pero la diferencia con las vecinas está dentro del ruido.

En total: **745 entrenamientos** y **686 configuraciones** de base-stock; ninguna toca las semillas del examen.

### Limitaciones

- Demanda simulada por el entorno; no se ha probado qué pasa si cambia su forma.
- El diagnóstico usa una sola semilla.
- La comparación CPU/GPU solo es de una semilla, 300 meses y una máquina; los beneficios de esa prueba (711 en CPU, 826 en GPU) son ruido de un entrenamiento tan corto y no se comparan.

## Presentación y vídeos

- `presentacion/index.html`: presentación interactiva de apoyo para la exposición (13 pantallas, flechas para avanzar, `F` para pantalla completa). Se regenera con `python scripts/generar_presentacion.py`.
- `videos/simulacion.mp4` y `videos/cadena_suministro.mp4`: el agente en acción con datos reales de un mes de examen (el segundo es una escena animada del mismo mes con azar y DQN).
  El código de este último está en `scripts/video_cadena/`.

## Declaración de uso de IA

Se ha usado un asistente de IA (Claude, de Anthropic) para planificar el proyecto, explicar conceptos, ayudar a escribir y depurar código y preparar la presentación y los vídeos.
El autor revisa, ejecuta y se responsabiliza de todo lo entregado. (Este apartado se ampliará en la memoria.)

## Licencia

MIT (ver `LICENSE`).