import os
import torch

# --- Entorno de Póker ---
# Opciones: "no-limit-holdem" (Texas Hold'em clásico) o "limit-holdem" (converge más rápido)
ENV_NAME = "no-limit-holdem"
NUM_PLAYERS = 2
SEED = 42

# --- Hardware (GPU CUDA automática si está disponible) ---
DEVICE = torch.device("cuda:0" if torch.cuda.is_available() else "cpu")

# --- Hiperparámetros de entrenamiento NFSP ---
NFSP_CONFIG = {
    "num_episodes": None,                  # None = INFINITO (solo para cuando presiones Ctrl+C)
    "evaluate_every": 100_000,              # Checkpoint + gráfico cada 100k manos
    "evaluate_num": 5_000,                 # Manos por evaluación (curva limpia)
    "hidden_layers_sizes": [512, 256],     # Red SL (misma forma -> compatible con tu --resume)
    "q_mlp_layers": [512, 256],            # Red RL
    "reservoir_buffer_capacity": 300_000,  # Seguro para 16 GB de RAM
    "q_replay_memory_size": 300_000,
    "min_buffer_size_to_learn": 2_000,
    "q_replay_memory_init_size": 2_000,
    "anticipatory_param": 0.1,             # 10% RL (explota), 90% SL (promedio Nash)
    "batch_size": 1024,                    # Lotes grandes -> mejor uso de núcleos CUDA
    "q_batch_size": 1024,
    "train_every": 64,                     # Menos interrupciones CPU<->GPU -> más manos/seg
    "q_train_every": 64,
    "rl_learning_rate": 0.0005,
    "sl_learning_rate": 0.001,
    "q_epsilon_decay_steps": 1_000_000,    # Exploración gradual para entrenamientos largos
    "q_update_target_estimator_every": 2_000,
}

# --- Rutas del proyecto ---
BASE_DIR = os.path.dirname(os.path.abspath(__file__))
MODELS_DIR = os.path.join(BASE_DIR, "models", "nfsp")
LOGS_DIR = os.path.join(BASE_DIR, "results", "logs")
PLOTS_DIR = os.path.join(BASE_DIR, "results", "plots")

os.makedirs(MODELS_DIR, exist_ok=True)
os.makedirs(LOGS_DIR, exist_ok=True)
os.makedirs(PLOTS_DIR, exist_ok=True)