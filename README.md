# Poker IA: Agentes Competitivos en Entornos de Información Imperfecta

Evaluación comparativa de modelos dinámicos de aprendizaje por refuerzo (**NFSP**) frente a sistemas puramente estadísticos (**Monte Carlo + Valor Esperado**) en **Poker Texas Hold'em** utilizando el framework **RLCard** y **PyTorch**.

**Integrantes:**

* **Javier Argomedo** — Investigación y desarrollo del Agente Dinámico (RL / NFSP)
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
poker-ia/
├── README.md                  # Guía de instalación, arquitectura y uso del proyecto
├── requirements.txt           # Librerías necesarias (PyTorch + CUDA, RLCard, Treys, etc.)
├── config.py                  # Configuración global (variante de póker, GPU/CPU, episodios)
├── src/                       # Código fuente modular del proyecto
│   ├── __init__.py            # Permite importar 'src' como paquete de Python
│   ├── env_setup.py           # Crea y configura el entorno de Texas Hold'em en RLCard
│   ├── agents/                # Implementación de los agentes jugadores
│   │   ├── __init__.py
│   │   ├── monte_carlo.py     # Agente 1: Simulación Monte Carlo y Valor Esperado (EV)
│   │   └── nfsp_agent.py      # Agente 2: Configuración, guardado y carga del modelo NFSP
│   └── utils/                 # Utilidades transversales
│       ├── __init__.py
│       └── metrics.py         # Cálculo de winrate, BB/100 y guardado de logs en CSV
├── scripts/                   # Scripts ejecutables ordenados según las iteraciones
│   ├── 01_test_env.py         # Iteración 1: Prueba rápida del simulador base
│   ├── 02_test_mc.py          # Iteración 2: Prueba del Agente Monte Carlo vs rival aleatorio
│   ├── 03_train_nfsp.py       # Iteración 3: Entrenamiento self-play del Agente NFSP
│   └── 04_tournament.py       # Iteración 4: Torneo NFSP vs Monte Carlo y generación de gráficos
├── models/
│   └── nfsp/                  # Pesos entrenados (.pt) del modelo NFSP (excluidos en .gitignore)
└── results/
    ├── logs/                  # Historiales numéricos (.csv) de entrenamiento y torneos
    └── plots/                 # Gráficos de curvas de aprendizaje y resultados finales
```

---

## 5. Flujo de ejecución por iteración

Ejecuta siempre los scripts desde la **carpeta raíz** del proyecto usando el flag `-m` para evitar errores de importación de módulos.

*(Usa `python` en Windows o `python3` en WSL/Ubuntu)*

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
4. **Iteración 4 — Ejecutar torneo comparativo y generar gráficos:**
   ```bash
   python3 -m scripts.04_tournament
   ```

---

## 6. Entrenamiento, Pausa Segura e Integración del Agente NFSP

### Entrenar, pausar sin perder progreso y reanudar

El entrenamiento se ejecuta en modo **Self-Play** (dos agentes NFSP compitiendo entre sí) desde la raíz del proyecto:

* **Iniciar entrenamiento desde cero:**
  ```bash
  python3 -m scripts.03_train_nfsp
  ```
* **Pausar de forma segura (en el próximo checkpoint):**
  Presiona **`Ctrl + C` una sola vez**. El entrenamiento **no se cortará bruscamente**; terminará de llegar al próximo punto de checkpoint/evaluación, guardará los pesos, los buffers, el CSV y el gráfico, y luego se cerrará limpiamente sin perder ningún episodio. *(Si necesitas forzar la salida inmediata, presiona `Ctrl + C` una segunda vez).*
* **Reanudar exactamente donde quedó:**
  ```bash
  python3 -m scripts.03_train_nfsp --resume
  ```

### Obtener el modelo entrenado (importante para el equipo)

Todos los archivos `models/nfsp/*.pt` están excluidos en **`.gitignore`** para no sobrecargar el repositorio, por lo que **el modelo no se descarga al hacer `git clone` o `git pull`**.

Para usar el Agente NFSP en el torneo o en pruebas locales:
1. **Pedir el archivo `nfsp_best_deploy.pt` directamente a Javier** (es la versión liviana de solo pesos, ~5–10 MB, lista para correr en CPU o GPU).
2. Pegar el archivo recibido dentro de la carpeta:
   ```text
   models/nfsp/nfsp_best_deploy.pt
   ```

### Cómo importar y usar el agente NFSP en tu código

El modelo ya viene encapsulado para conectarse directamente al entorno de RLCard (detecta GPU o CPU de forma automática):

```python
from src.env_setup import make_env
from src.agents.nfsp_agent import load_nfsp_agent

# 1. Crear el entorno de Texas Hold'em
env = make_env()

# 2. Cargar el agente NFSP entrenado
nfsp_agent = load_nfsp_agent("models/nfsp/nfsp_best_deploy.pt")
# Si prefieres forzar CPU explícitamente:
# nfsp_agent = load_nfsp_agent("models/nfsp/nfsp_best_deploy.pt", device="cpu")

# 3. Conectar al entorno frente a otro agente (ej. Agente Monte Carlo)
env.set_agents([nfsp_agent, otro_agente])

# 4. Ejecutar una mano de evaluación (usa política promedio / equilibrio de Nash)
trajectories, payoffs = env.run(is_training=False)
```

---

## 7. Notas importantes para el equipo

* **Consistencia en `config.py`:** cualquier cambio en la variante de póker (`no-limit-holdem` vs `limit-holdem`) o en la arquitectura del modelo debe mantenerse sincronizado en `config.py`.