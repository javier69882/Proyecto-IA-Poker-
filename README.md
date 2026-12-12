# Poker IA: Agentes Competitivos en Entornos de Información Imperfecta

Evaluación comparativa de modelos dinámicos de aprendizaje por refuerzo (**NFSP** y **NFSP Adaptativo**) frente a sistemas puramente estadísticos (**Monte Carlo + Valor Esperado**) en **Poker Texas Hold'em (No-Limit)** utilizando el framework **RLCard** y **PyTorch**.

**Integrantes:**

* **Javier Argomedo** — Investigación y desarrollo del Agente Dinámico (RL / NFSP y NFSP Adaptativo)
* **Diego Arriagada** — Desarrollo matemático del Agente Estadístico (Monte Carlo / EV)
* **Víctor Galaz** — Entorno Python, integración de Framework y métricas de desempeño

---

## 1. Requisitos previos

* **Python 3.10 o superior** instalado.
* *(Opcional, recomendado para entrenar rápido)* Tarjeta gráfica **NVIDIA** con drivers actualizados para aceleración con **CUDA**. Si no tienes GPU NVIDIA, el proyecto funcionará automáticamente en CPU.

---

## 2. Instalación de librerías (sin entorno virtual)

Abre una terminal en la carpeta raíz del proyecto (donde está ubicado `requirements.txt`) y ejecuta el comando correspondiente a tu sistema operativo:

### En Windows (PowerShell o CMD)

```bash
pip install -r requirements.txt
```

### En WSL / Ubuntu (24.04 o superior)

En versiones recientes de Ubuntu, `pip` requiere el flag `--break-system-packages` para instalar librerías de forma global sin crear un entorno virtual (no uses `sudo`):

```bash
pip install --break-system-packages -r requirements.txt
```

---

## 3. Verificar instalación y GPU (CUDA)

Una vez terminada la instalación, ejecuta este comando para confirmar que `rlcard` y `torch` funcionan correctamente y si tu GPU fue detectada:

**Windows:**

```bash
python -c "import torch, rlcard; print('CUDA disponible:', torch.cuda.is_available()); print('Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

**WSL / Ubuntu:**

```bash
python3 -c "import torch, rlcard; print('CUDA disponible:', torch.cuda.is_available()); print('Dispositivo:', torch.cuda.get_device_name(0) if torch.cuda.is_available() else 'CPU')"
```

### Solución rápida si tienes GPU NVIDIA pero imprime `CUDA disponible: False`

Fuerza la reinstalación de PyTorch con soporte CUDA:

* **Windows:**
  ```bash
  pip uninstall -y torch
  pip install torch --index-url https://download.pytorch.org/whl/cu128
  ```
* **WSL / Ubuntu:**
  ```bash
  pip uninstall -y --break-system-packages torch
  pip install --break-system-packages torch --index-url https://download.pytorch.org/whl/cu128
  ```

---

## 4. Estructura de carpetas y archivos

```text
Proyecto-IA-Poker-/
├── README.md                      # Guía de instalación, arquitectura y comandos del proyecto
├── requirements.txt               # Librerías necesarias (PyTorch + CUDA, RLCard, Treys, etc.)
├── config.py                      # Configuración global (variante de póker, GPU/CPU, hiperparámetros)
├── src/                           # Código fuente modular del proyecto
│   ├── __init__.py                # Permite importar 'src' como paquete de Python
│   ├── env_setup.py               # Crea y configura el entorno de Texas Hold'em en RLCard
│   ├── agents/                    # Implementación de los agentes jugadores
│   │   ├── __init__.py
│   │   ├── monte_carlo.py         # Agente 1: Simulación Monte Carlo y Valor Esperado (EV)
│   │   ├── nfsp_agent.py          # Agente 2: NFSP con estado enriquecido (116 features), guardado y carga
│   │   └── adaptive_nfsp.py       # Agente 2B: Wrapper NFSP con memoria promedio del rival
│   └── utils/                     # Utilidades transversales
│       ├── __init__.py
│       └── metrics.py             # Cálculo de winrate, BB/100, logs CSV y gráficos
├── scripts/                       # Scripts ejecutables ordenados por iteración
│   ├── 01_test_env.py             # Iteración 1: Prueba rápida del simulador base
│   ├── 02_test_mc.py              # Iteración 2: Prueba del Agente Monte Carlo vs rival aleatorio
│   ├── 03_train_nfsp.py           # Iteración 3: Entrenamiento self-play del Agente NFSP
│   ├── 04_tournament.py           # Iteración 4: Torneo NFSP vs Monte Carlo y generación de gráficos
│   ├── 05_compare_adaptive.py     # Iteración 5: Torneo H2H NFSP Adaptativo vs NFSP Puro
│   └── 06_play_gui.py             # Interfaz gráfica para jugar o ver partidas de Poker
├── models/
│   └── nfsp/
│       ├── nfsp_best_deploy.pt    # Modelo liviano (mejor evaluación) — incluido en el repositorio
│       ├── nfsp_latest_deploy.pt  # Modelo liviano (último checkpoint) — incluido en el repositorio
│       └── *_ckpt.pt              # Checkpoints completos con buffers (excluidos en .gitignore)
└── results/
    ├── logs/                      # Historiales numéricos (.csv) de entrenamiento y torneos
    └── plots/                     # Gráficos de curvas de aprendizaje y comparativas H2H
```

---

## 5. Flujo de ejecución de comandos

Ejecuta siempre los scripts desde la **carpeta raíz** del proyecto usando el flag `-m` para evitar errores de importación de módulos.

*(Usa `python` en Windows o `python3` en WSL/Ubuntu).*

1. **Iteración 1 — Probar el simulador base:**
   ```bash
   python3 -m scripts.01_test_env
   ```
2. **Iteración 2 — Probar el Agente Estadístico (Monte Carlo + EV):**
   ```bash
   python3 -m scripts.02_test_mc
   ```
3. **Iteración 3 — Entrenar el Agente Dinámico (NFSP):**
   ```bash
   python3 -m scripts.03_train_nfsp
   ```
4. **Iteración 4 — Ejecutar torneo comparativo principal (NFSP vs Monte Carlo):**
   ```bash
   python3 -m scripts.04_tournament
   ```
5. **Iteración 5 — Ejecutar torneo de prueba H2H (NFSP Adaptativo vs NFSP Puro):**
   ```bash
   python3 -m scripts.05_compare_adaptive --model latest --hands 20000
   ```
6. **Iteración 6 — Jugar contra NFSP o visualizar una partida:**
   ```bash
   python3 -m scripts.06_play_gui --p0 human --p1 nfsp --model latest
   ```
   o
   ```bash
   python3 -m scripts.06_play_gui --p0 adaptive --p1 nfsp --model latest
   ```

---

## 6. Entrenamiento, Pausa Segura y Modelos Livianos

### Entrenar, pausar sin perder progreso y reanudar

El entrenamiento se ejecuta en modo **Self-Play** (dos agentes NFSP compitiendo entre sí) con evaluación periódica en una mesa separada frente a un rival aleatorio:

* **Iniciar entrenamiento desde cero:**
  ```bash
  python3 -m scripts.03_train_nfsp
  ```
* **Entrenar con un límite específico de episodios:**
  ```bash
  python3 -m scripts.03_train_nfsp --episodes 1000000
  ```
* **Pausar de forma segura (en el próximo checkpoint):**
  Presiona **`Ctrl + C` una sola vez**. El script activará una pausa programada, completará el ciclo hasta el próximo checkpoint, guardará los pesos, los buffers, el CSV y el gráfico, y se cerrará limpiamente. *(Presiona `Ctrl + C` una segunda vez solo si necesitas forzar una salida inmediata).*
* **Reanudar exactamente donde quedó:**
  ```bash
  python3 -m scripts.03_train_nfsp --resume
  ```

### Modelos livianos incluidos en el repositorio (listos para usar)

Las versiones livianas de despliegue (**solo pesos de la red neuronal**, sin los buffers de memoria de entrenamiento) están subidas directamente al repositorio en `models/nfsp/`, por lo que **todo el equipo puede utilizarlas de inmediato tras hacer `git clone` o `git pull`**:

* **`models/nfsp/nfsp_latest_deploy.pt`:** Última versión entrenada (mayor cantidad de manos de *self-play* acumuladas).
* **`models/nfsp/nfsp_best_deploy.pt`:** Versión que obtuvo el pico más alto durante las evaluaciones periódicas.

*(Nota: únicamente los checkpoints pesados `*_ckpt.pt` que guardan las memorias para reanudar entrenamiento se mantienen excluidos en `.gitignore`).*

---

## 7. Torneo de prueba H2H: NFSP Adaptativo vs NFSP Puro

El script `scripts/05_compare_adaptive.py` permite evaluar si la capa de memoria promedio del rival mejora o mantiene el desempeño frente al modelo NFSP base.

### ¿Cómo funciona el enfrentamiento?

* **Asientos balanceados (50/50):** El total de manos se divide en dos rondas iguales. En la Ronda 1 el agente adaptativo juega en el **Asiento 0** y en la Ronda 2 cambia al **Asiento 1**, eliminando cualquier sesgo por posición de ciegas (Small Blind / Big Blind).
* **Reinicio de memoria entre rondas:** Al cambiar de asiento se llama automáticamente a `reset_memory()` para que cada ronda comience sin sesgo previo.
* **Evaluación estadística:** Calcula el rendimiento en **BB/100** con su **Intervalo de Confianza al 95%** y **valor $p$** para determinar si la diferencia es estadísticamente significativa o un empate técnico dentro del margen de azar.
* **Diagnóstico completo:** Imprime en consola la distribución porcentual de acciones (`Fold`, `Check/Call`, `½ Pozo`, `Pozo`, `All-in`), el perfil detectado del rival y guarda el gráfico de convergencia en `results/plots/puro_vs_adaptativo.png`.

### Comandos del torneo de prueba

* **Ejecución estándar (20,000 manos en CPU usando `latest`):**
  ```bash
  python3 -m scripts.05_compare_adaptive --model latest --hands 20000
  ```
* **Probar usando el modelo `best`:**
  ```bash
  python3 -m scripts.05_compare_adaptive --model best --hands 20000
  ```
* **Ajustar la ventana de memoria y la fuerza de explotación:**
  ```bash
  python3 -m scripts.05_compare_adaptive --model latest --hands 20000 --window 100 --strength 0.35
  ```
* **Ejecutar usando GPU (CUDA):**
  ```bash
  python3 -m scripts.05_compare_adaptive --model latest --hands 20000 --device cuda
  ```

---

## 8. Cómo usar el agente NFSP y el adaptativo

Ambos agentes son compatibles directamente con el entorno de RLCard (`make_env()`). La función `load_nfsp_agent` carga el modelo liviano y adapta los pesos automáticamente al dispositivo disponible (GPU o CPU).

### Uso básico del NFSP Puro y del NFSP Adaptativo

```python
from src.agents.nfsp_agent import load_nfsp_agent
from src.agents.adaptive_nfsp import AdaptiveNFSPAgent

base_nfsp = load_nfsp_agent("models/nfsp/nfsp_latest_deploy.pt")
adaptive_nfsp = AdaptiveNFSPAgent(base_nfsp, window=100, exploit_strength=0.35)

# Importante: reinicia la memoria cada vez que cambies de rival
adaptive_nfsp.reset_memory()

# ... correr tournament(env, 5000) ...

# Al terminar, puedes imprimir qué perfil detectó del oponente (buenísimo para la presentación)
print(adaptive_nfsp.get_opponent_profile())
```

### Ejemplo completo conectado al entorno

```python
from src.env_setup import make_env
from src.agents.nfsp_agent import load_nfsp_agent
from src.agents.adaptive_nfsp import AdaptiveNFSPAgent

# 1. Crear el entorno de Texas Hold'em
env = make_env()

# 2. Cargar el modelo liviano (puedes pasar device="cpu" para forzar CPU)
base_nfsp = load_nfsp_agent("models/nfsp/nfsp_latest_deploy.pt", device="cpu")

# 3. (Opcional) Envolverlo con memoria promedio del rival
adaptive_nfsp = AdaptiveNFSPAgent(base_nfsp, window=100, exploit_strength=0.35)
adaptive_nfsp.reset_memory()

# 4. Conectar al entorno frente a otro agente (ej. Monte Carlo o Random)
env.set_agents([adaptive_nfsp, otro_agente])

# 5. Ejecutar una mano de evaluación
trajectories, payoffs = env.run(is_training=False)
```

---

## 9. Notas importantes para el equipo

* **Consistencia en `config.py`:** cualquier cambio en la variante de póker (`no-limit-holdem` vs `limit-holdem`) o en la arquitectura del modelo debe mantenerse sincronizado en `config.py`.
* **No subir checkpoints pesados:** los archivos `*_ckpt.pt` contienen los buffers completos de entrenamiento y superan el límite recomendado de GitHub; sube únicamente los modelos `*_deploy.pt`.