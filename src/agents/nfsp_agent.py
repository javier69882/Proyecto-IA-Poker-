import os
import numpy as np
import torch
from rlcard.agents import NFSPAgent
import config

# Mapa determinista de las 52 cartas de RLCard (ej. 'SA', 'HT', 'D2', 'CK') -> índice 0..51
_SUITS = "SHDC"
_RANKS = "A23456789TJQK"
CARD_TO_IDX = {
    s + r: i
    for i, (s, r) in enumerate((s, r) for s in _SUITS for r in _RANKS)
}

# 52 (privadas) + 52 (comunitarias) + 4 (ronda) + 8 (fichas/pozo normalizados) = 116
RICH_OBS_DIM = 116
STATE_VERSION = "rich_v1"


def extract_rich_obs(state: dict) -> np.ndarray:
    """Construye un vector de 116 features en [0, 1] separando cartas privadas y comunitarias."""
    obs = np.zeros(RICH_OBS_DIM, dtype=np.float32)
    raw = state.get("raw_obs", {})

    # 1. Cartas privadas del agente (0..51)
    for card in raw.get("hand", []):
        key = card.get_index() if hasattr(card, "get_index") else str(card)
        idx = CARD_TO_IDX.get(key)
        if idx is not None:
            obs[idx] = 1.0

    # 2. Cartas comunitarias en la mesa (52..103)
    public_cards = raw.get("public_cards", [])
    for card in public_cards:
        key = card.get_index() if hasattr(card, "get_index") else str(card)
        idx = CARD_TO_IDX.get(key)
        if idx is not None:
            obs[52 + idx] = 1.0

    # 3. Ronda actual en one-hot (104..107: Pre-flop, Flop, Turn, River)
    n_pub = len(public_cards)
    if n_pub == 0:
        obs[104] = 1.0
    elif n_pub == 3:
        obs[105] = 1.0
    elif n_pub == 4:
        obs[106] = 1.0
    else:
        obs[107] = 1.0

    # 4. Contexto de apuestas normalizado a [0, 1] (108..115)
    my_chips = float(raw.get("my_chips", 0.0))
    all_chips = raw.get("all_chips")
    if all_chips:
        pot = float(sum(all_chips))
        opp_chips = max(0.0, pot - my_chips)
    else:
        pot = my_chips * 2.0
        opp_chips = my_chips

    to_call = max(0.0, opp_chips - my_chips)
    pot_odds = to_call / (pot + to_call) if (pot + to_call) > 0.0 else 0.0

    obs[108] = min(my_chips / 100.0, 1.0)
    obs[109] = min(opp_chips / 100.0, 1.0)
    obs[110] = min(pot / 200.0, 1.0)
    obs[111] = min(to_call / 100.0, 1.0)
    obs[112] = pot_odds
    obs[113] = max(0.0, 1.0 - my_chips / 100.0)
    obs[114] = max(0.0, 1.0 - opp_chips / 100.0)
    obs[115] = 1.0 if to_call > 0.0 else 0.0

    return obs


class PokerNFSPAgent:
    """Wrapper transparente sobre NFSPAgent que inyecta el estado de 116 features."""

    def __init__(self, nfsp_agent: NFSPAgent):
        self.agent = nfsp_agent
        self.use_raw = False
        self.state_version = STATE_VERSION

    @property
    def evaluate_with(self):
        return self.agent.evaluate_with

    @property
    def device(self):
        return self.agent.device

    def set_device(self, device):
        if hasattr(self.agent, "set_device"):
            self.agent.set_device(device)
        else:
            self.agent.device = device

    def _transform_state(self, state: dict) -> dict:
        obs = state.get("_rich_obs")
        if obs is None:
            obs = extract_rich_obs(state)
            state["_rich_obs"] = obs
        return {**state, "obs": obs}

    def sample_episode_policy(self):
        self.agent.sample_episode_policy()

    def step(self, state: dict):
        return self.agent.step(self._transform_state(state))

    def eval_step(self, state: dict):
        return self.agent.eval_step(self._transform_state(state))

    def feed(self, ts):
        state, action, reward, next_state, done = ts
        rich_ts = (
            self._transform_state(state),
            action,
            reward,
            self._transform_state(next_state),
            done,
        )
        self.agent.feed(rich_ts)


def _unwrap(agent) -> NFSPAgent:
    return agent.agent if isinstance(agent, PokerNFSPAgent) else agent


def create_nfsp_agent(env, device=None) -> PokerNFSPAgent:
    """Inicializa un agente NFSP con estado enriquecido (116 features)."""
    device = device or config.DEVICE
    cfg = config.NFSP_CONFIG

    nfsp = NFSPAgent(
        num_actions=env.num_actions,
        state_shape=[RICH_OBS_DIM],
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
    return PokerNFSPAgent(nfsp)


def save_nfsp_checkpoint(agent, directory: str, filename: str) -> str:
    """Guarda el checkpoint COMPLETO (incluye memorias) para pausar y reanudar."""
    os.makedirs(directory, exist_ok=True)
    inner = _unwrap(agent)
    ckpt = dict(inner.checkpoint_attributes())
    if isinstance(agent, PokerNFSPAgent):
        ckpt["poker_state_version"] = STATE_VERSION
    filepath = os.path.join(directory, filename)
    torch.save(ckpt, filepath)
    return filepath


def save_nfsp_deploy(agent, directory: str, filename: str = "nfsp_best_deploy.pt") -> str:
    """Guarda el modelo LIVIANO (solo pesos de redes, sin buffers) para el equipo."""
    os.makedirs(directory, exist_ok=True)
    inner = _unwrap(agent)
    ckpt = dict(inner.checkpoint_attributes())
    if isinstance(agent, PokerNFSPAgent):
        ckpt["poker_state_version"] = STATE_VERSION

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


def load_nfsp_agent(filepath: str, device=None, apply_config: bool = False):
    """Carga un agente NFSP (liviano o completo) y fuerza los pesos al dispositivo destino."""
    target_device = torch.device(device or config.DEVICE)
    raw_ckpt = torch.load(filepath, map_location=target_device, weights_only=False)
    ckpt = dict(raw_ckpt)
    state_version = ckpt.pop("poker_state_version", None)

    # Sobrescribir el dispositivo guardado en el checkpoint antes de reconstruir las redes
    ckpt["device"] = target_device
    if isinstance(ckpt.get("rl_agent"), dict):
        rl_ckpt = dict(ckpt["rl_agent"])
        rl_ckpt["device"] = target_device
        # RLCard reconstruye los estimadores usando su propio device guardado.
        # map_location mueve los tensores, pero no cambia este metadato.
        for est_name in ("q_estimator", "target_estimator"):
            if isinstance(rl_ckpt.get(est_name), dict):
                est_ckpt = dict(rl_ckpt[est_name])
                est_ckpt["device"] = target_device
                rl_ckpt[est_name] = est_ckpt
        ckpt["rl_agent"] = rl_ckpt

    nfsp = NFSPAgent.from_checkpoint(ckpt)
    nfsp.device = target_device
    if hasattr(nfsp, "policy_network"):
        nfsp.policy_network.to(target_device)

    if hasattr(nfsp, "_rl_agent") and nfsp._rl_agent is not None:
        rl = nfsp._rl_agent
        rl.device = target_device
        for est_name in ("q_estimator", "target_estimator"):
            est = getattr(rl, est_name, None)
            if est is not None:
                est.device = target_device
                if hasattr(est, "qnet"):
                    est.qnet.to(target_device)

    if apply_config:
        cfg = config.NFSP_CONFIG
        nfsp.train_every = cfg["train_every"]
        nfsp.batch_size = cfg["batch_size"]
        nfsp.min_buffer_size_to_learn = cfg["min_buffer_size_to_learn"]
        rl = nfsp._rl_agent
        rl.train_every = cfg["q_train_every"]
        rl.batch_size = cfg["q_batch_size"]
        rl.replay_memory_init_size = cfg["q_replay_memory_init_size"]
        rl.update_target_estimator_every = cfg["q_update_target_estimator_every"]
        if hasattr(rl, "memory"):
            rl.memory.batch_size = cfg["q_batch_size"]

    if state_version == STATE_VERSION:
        return PokerNFSPAgent(nfsp)
    return nfsp