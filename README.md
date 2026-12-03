# Gestión de stock con aprendizaje por refuerzo

Proyecto de la asignatura **Introducción a la Inteligencia Artificial** (Grado en Ciencia de Datos e IA, UMH, curso 2026/27).
Autor: Eduardo Rosales Finelli.

Un agente aprende a decidir **cuánto pedir cada día** en una cadena de suministro (materias primas → fábrica → distribuidor → tienda)
con demanda aleatoria. Se comparan dos métodos programados desde cero (**Q-learning con tabla** y **DQN**) con dos referencias
(**agente al azar** y **regla base-stock**). Como ampliaciones: Double DQN, reward shaping y un vídeo del agente en acción.

- Entorno: [`gym-invmgmt`](https://pypi.org/project/gym-invmgmt/) (`GymInvMgmt/Serial-v0`), compatible con Gymnasium. No se ha programado ningún entorno propio.
- Hardware: portátil con Core i9-14900HX (≈ 8.300 pasos/s medidos). El Q-learning con tabla usa solo CPU (barridos repartidos entre procesos); la GPU se usará en las redes neuronales (DQN / Double DQN).

## Estado del proyecto

| Parte | Estado |
|---|---|
| Estructura del repositorio y configuración | hecho |
| Baselines (azar y base-stock) | hecho |
| Discretización del estado (625 situaciones) | hecho |
| Q-learning con tabla (5 semillas, evaluación voraz aparte) | hecho |
| Barrido de hiperparámetros del Q-learning (α y bajada de ε, 5×5×5 semillas) | hecho |
| DQN | pendiente |
| Double DQN, comparación CPU/GPU, reward shaping, vídeo | pendiente |

## Instalación (Windows, Python 3.12)

```powershell
git clone https://github.com/ERosalesFinelli/rl-gestion-stock.git
cd rl-gestion-stock
py -3.12 -m venv .venv
.venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

## Cómo reproducir los experimentos

Todos los ajustes (semillas, niveles de pedido, etc.) están en `configs/*.yaml`, no dentro del código.

```powershell
python scripts/comprobar_entorno.py   # comprueba la instalación y mide la velocidad
python tests/test_entorno.py          # pruebas rápidas del entorno
python tests/test_discretizador.py    # pruebas de los tramos
python tests/test_agente_q.py         # pruebas de la fórmula del Q-learning
python scripts/run_baselines.py       # azar, azar con 125 acciones y base-stock -> results/baselines.csv
python scripts/barrido_q.py           # barrido de hiperparámetros (en paralelo) -> results/barrido_q.csv
python scripts/entrenar_q.py          # Q-learning con 5 semillas y examen final -> results/q_*.csv y results/models/
python scripts/graficas_q.py          # figuras -> results/figures/
```

Las semillas son fijas: reejecutar `entrenar_q.py` da exactamente las mismas tablas guardadas.
Para elegir ajustes se usan semillas de **validación** (2000+); el resultado final se mide con las semillas de **examen** (1000+), que nunca se usan para elegir nada.

## Estructura

```
configs/        ajustes de los experimentos (YAML)
src/rlstock/    código: entorno, baselines, evaluación, discretizador, agente Q y entrenamiento
scripts/        programas que se ejecutan: comprobación, baselines, barrido, entrenamiento, gráficas
tests/          pruebas rápidas
results/        resultados en crudo (CSV) de todo lo que aparece en la memoria
results/models/ modelos entrenados (menos de 50 MB)
results/figures/ gráficas de la memoria
videos/         vídeo del agente en acción (pendiente)
```

## Formulación como MDP (resumen)

- **Estado:** 15 números (stock de cada almacén, pedidos en camino, demanda reciente). Para la tabla se agrupan en tramos.
- **Acciones:** 3 pedidos (tienda, distribuidor, fábrica), cada uno con 5 niveles (`[0, 10, 20, 40, 80]`) → 125 acciones.
- **Recompensa:** beneficio de cada día. **γ** = 0,99 (fijo en el barrido del Q-learning; el barrido varía α y la bajada de ε).
- **Final:** 30 días, truncamiento por tiempo (no es estado terminal).

## Resultados (provisionales hasta terminar la DQN)

Beneficio medio por episodio de 30 días, evaluación voraz (ε = 0) en 50 episodios con semillas 1000–1049:

| Agente | Beneficio medio | Desviación |
|---|---|---|
| Azar (pedidos continuos) | ≈ −30.390 | ≈ 2.720 (entre episodios) |
| Azar con las mismas 125 acciones | ≈ 485 | ≈ 133 (entre episodios) |
| **Q-learning con tabla** (α = 0,05; bajada de ε = 0,999; 3.000 episodios) | **≈ 816** | **≈ 48 (entre 5 semillas)** |
| Base-stock (200, 100, 100) | ≈ 857 | ≈ 21 (entre episodios) |

El Q-learning supera con claridad al azar justo y llega a ≈ 95 % del beneficio de base-stock, sin alcanzarlo de forma consistente
(dos de cinco semillas lo igualan o superan ligeramente, dentro del ruido).
Datos en `results/baselines.csv`, `results/q_evaluacion.csv`, `results/barrido_q.csv` y `results/q_entrenamiento.csv`; figuras en `results/figures/`.

## Declaración de uso de IA

Se ha usado un asistente de IA (Claude, de Anthropic) para planificar el proyecto, explicar conceptos y ayudar a escribir y depurar código.
El autor revisa, ejecuta y se responsabiliza de todo lo entregado. (Este apartado se ampliará en la memoria.)

## Licencia

MIT (ver `LICENSE`).