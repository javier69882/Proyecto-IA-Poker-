import os
import torch
from rlcard.agents import NFSPAgent
import config


def create_nfsp_agent(env, device=None) -> NFSPAgent:
    """Inicializa un agente NFSP con los hiperparámetros definidos en config.py."""
    device = device or config.DEVICE
    cfg = config.NFSP_CONFIG

    agent = NFSPAgent(
        num_actions=env.num_actions,
        state_shape=env.state_shape[0],
        hidden_layers_sizes=cfg["hidden_layers_sizes"],
        reservoir_buffer_capacity=cfg["reservoir_buffer_capacity"],
        anticipatory_param=cfg["anticipatory_param"],
        batch_size=cfg["batch_size"],
        train_every=cfg["train_every"],
        rl_learning_rate=cfg["rl_learning_rate"],
        sl_learning_rate=cfg["sl_learning_rate"],
        min_buffer_size_to_learn=cfg["min_buffer_size_to_learn"],
        q_replay_memory_size=cfg["q_replay_memory_size"],
        q_replay_memory_init_size=cfg["q_replay_memory_init_size"],
        q_batch_size=cfg["q_batch_size"],
        q_train_every=cfg["q_train_every"],
        q_mlp_layers=cfg["q_mlp_layers"],
        q_epsilon_decay_steps=cfg["q_epsilon_decay_steps"],
        q_update_target_estimator_every=cfg["q_update_target_estimator_every"],
        evaluate_with="average_policy",
        device=device,
    )
    return agent


def save_nfsp_checkpoint(agent: NFSPAgent, directory: str, filename: str) -> str:
    """Guarda el checkpoint COMPLETO (incluye memorias) para pausar y reanudar entrenamiento."""
    os.makedirs(directory, exist_ok=True)
    agent.save_checkpoint(directory, filename=filename)
    return os.path.join(directory, filename)


def save_nfsp_deploy(agent: NFSPAgent, directory: str, filename: str = "nfsp_best_deploy.pt") -> str:
    """Guarda el modelo LIVIANO (solo pesos de redes, sin buffers).
    Pesa pocos MB, ideal para subir a GitHub y que el equipo lo use en el torneo.
    """
    os.makedirs(directory, exist_ok=True)
    ckpt = dict(agent.checkpoint_attributes())

    # Vaciamos los buffers con copia superficial para no duplicar uso de RAM
    if isinstance(ckpt.get("reservoir_buffer"), dict):
        rb = dict(ckpt["reservoir_buffer"])
        for key in ("data", "memory"):
            if key in rb:
                rb[key] = []
        if "add_count" in rb:
            rb["add_count"] = 0
        ckpt["reservoir_buffer"] = rb

    if isinstance(ckpt.get("rl_agent"), dict):
        rl = dict(ckpt["rl_agent"])
        if isinstance(rl.get("memory"), dict):
            mem = dict(rl["memory"])
            if "memory" in mem:
                mem["memory"] = []
            rl["memory"] = mem
        ckpt["rl_agent"] = rl

    filepath = os.path.join(directory, filename)
    torch.save(ckpt, filepath)
    return filepath


def load_nfsp_agent(filepath: str, device=None, apply_config: bool = False) -> NFSPAgent:
    """Carga un agente NFSP (liviano o checkpoint completo) en GPU o CPU sin errores."""
    device = device or config.DEVICE
    checkpoint = torch.load(filepath, map_location=device, weights_only=False)
    agent = NFSPAgent.from_checkpoint(checkpoint)
    if hasattr(agent, "set_device"):
        agent.set_device(device)
    else:
        agent.device = device

    # Al reanudar entrenamiento, re-aplicamos batch y frecuencia de config.py
    if apply_config:
        cfg = config.NFSP_CONFIG
        agent.train_every = cfg["train_every"]
        agent.batch_size = cfg["batch_size"]
        agent.min_buffer_size_to_learn = cfg["min_buffer_size_to_learn"]
        rl = agent._rl_agent
        rl.train_every = cfg["q_train_every"]
        rl.batch_size = cfg["q_batch_size"]
        rl.replay_memory_init_size = cfg["q_replay_memory_init_size"]
        rl.update_target_estimator_every = cfg["q_update_target_estimator_every"]
        if hasattr(rl, "memory"):
            rl.memory.batch_size = cfg["q_batch_size"]

    return agent