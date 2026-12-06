from collections import deque
import numpy as np

from src.agents.nfsp_agent import PokerNFSPAgent, extract_rich_obs

# Índices estándar de acciones en RLCard no-limit-holdem
ACT_FOLD = 0
ACT_CHECK_CALL = 1
ACT_RAISE_HALF = 2
ACT_RAISE_POT = 3
ACT_ALL_IN = 4


class AdaptiveNFSPAgent:
    """Wrapper de NFSP con memoria promedio del rival (sin reentrenamiento).

    Usa la política promedio del PokerNFSPAgent entrenado como base Nash y aplica
    ajustes suaves y acotados sobre las probabilidades de acción según el perfil
    estadístico reciente del oponente.
    """

    def __init__(
        self,
        base_agent: PokerNFSPAgent,
        window: int = 100,
        min_hands: int = 30,
        ramp_hands: int = 50,
        exploit_strength: float = 0.35,
    ):
        self.base = base_agent
        self.use_raw = False
        self.window = window
        self.min_hands = min_hands
        self.ramp_hands = ramp_hands
        self.exploit_strength = exploit_strength
        self.reset_memory()

    @property
    def evaluate_with(self):
        return self.base.evaluate_with

    @property
    def device(self):
        return self.base.device

    def reset_memory(self):
        """Reinicia el perfil del oponente (llamar al cambiar de rival en torneos)."""
        self.hands_seen = 0
        self._agg_history = deque(maxlen=self.window)
        self._allin_history = deque(maxlen=self.window)
        self._fold_to_bet_history = deque(maxlen=self.window)

        # Estado de la mano en curso para detectar transiciones entre manos
        self._prev_hand = None
        self._prev_n_pub = -1
        self._prev_my_chips = -1.0
        self._hand_opp_raised = False
        self._hand_opp_allin = False
        self._pending_bet_check = False

    def get_opponent_profile(self) -> dict:
        """Devuelve las métricas promedio observadas del rival actual."""
        agg = float(np.mean(self._agg_history)) if self._agg_history else 0.40
        allin = float(np.mean(self._allin_history)) if self._allin_history else 0.10
        fold_rate = (
            float(np.mean(self._fold_to_bet_history))
            if len(self._fold_to_bet_history) >= 10
            else None
        )
        conf = min(1.0, max(0.0, (self.hands_seen - self.min_hands) / max(1, self.ramp_hands)))

        if self.hands_seen < self.min_hands:
            archetype = "Recolectando datos (NFSP puro)"
        elif allin > 0.25 or agg > 0.65:
            archetype = "Agresivo / Maníaco"
        elif fold_rate is not None and fold_rate > 0.55:
            archetype = "Miedoso / Tight-Passive"
        elif fold_rate is not None and fold_rate < 0.25:
            archetype = "Calling Station"
        elif agg < 0.25:
            archetype = "Pasivo"
        else:
            archetype = "Balanceado"

        return {
            "hands_seen": self.hands_seen,
            "confidence": round(conf, 2),
            "agg_rate": round(agg, 3),
            "allin_rate": round(allin, 3),
            "fold_to_bet_rate": round(fold_rate, 3) if fold_rate is not None else None,
            "fold_samples": len(self._fold_to_bet_history),
            "archetype": archetype,
        }

    def _update_memory(self, raw: dict):
        hand_cards = raw.get("hand", [])
        hand_key = tuple(
            sorted(c.get_index() if hasattr(c, "get_index") else str(c) for c in hand_cards)
        )
        public_cards = raw.get("public_cards", [])
        n_pub = len(public_cards)

        my_chips = float(raw.get("my_chips", 0.0))
        all_chips = raw.get("all_chips")
        if all_chips:
            pot = float(sum(all_chips))
            opp_chips = max(0.0, pot - my_chips)
        else:
            opp_chips = my_chips
        to_call = max(0.0, opp_chips - my_chips)

        is_new_hand = self._prev_hand is not None and (
            hand_key != self._prev_hand
            or n_pub < self._prev_n_pub
            or my_chips < self._prev_my_chips
        )

        # Resolver si el rival se retiró ante nuestra apuesta previa (solo antes del River)
        if self._pending_bet_check:
            self._fold_to_bet_history.append(1.0 if is_new_hand else 0.0)
            self._pending_bet_check = False

        # Cerrar registro de la mano anterior
        if is_new_hand:
            self.hands_seen += 1
            self._agg_history.append(1.0 if self._hand_opp_raised else 0.0)
            self._allin_history.append(1.0 if self._hand_opp_allin else 0.0)
            self._hand_opp_raised = False
            self._hand_opp_allin = False

        # Registrar señales de la mano actual (ignorando ciegas iniciales SB=1 / BB=2)
        if to_call > 0.0 and (opp_chips > 2.0 or n_pub > 0):
            self._hand_opp_raised = True
        if opp_chips >= 95.0:
            self._hand_opp_allin = True

        self._prev_hand = hand_key
        self._prev_n_pub = n_pub
        self._prev_my_chips = my_chips

        return n_pub, my_chips, opp_chips, to_call

    def _adjust_probs(self, probs: np.ndarray, to_call: float) -> np.ndarray:
        if self.hands_seen < self.min_hands or len(probs) < 5:
            return probs

        conf = min(1.0, (self.hands_seen - self.min_hands) / max(1, self.ramp_hands))
        s = self.exploit_strength * conf
        if s <= 0.0:
            return probs

        p = np.array(probs, dtype=np.float64, copy=True)
        mult = np.ones_like(p)

        agg = float(np.mean(self._agg_history)) if self._agg_history else 0.40
        allin = float(np.mean(self._allin_history)) if self._allin_history else 0.10
        fold_rate = (
            float(np.mean(self._fold_to_bet_history))
            if len(self._fold_to_bet_history) >= 10
            else None
        )
        total_raise_prob = p[ACT_RAISE_HALF] + p[ACT_RAISE_POT] + p[ACT_ALL_IN]

        # 1. Rival miedoso -> presionar más en decisiones cerradas
        if fold_rate is not None and fold_rate > 0.55:
            excess = min(1.0, (fold_rate - 0.55) / 0.35)
            mult[ACT_RAISE_HALF] *= 1.0 + s * 1.4 * excess
            mult[ACT_RAISE_POT] *= 1.0 + s * 1.2 * excess
            if to_call == 0.0:
                mult[ACT_CHECK_CALL] *= max(0.65, 1.0 - s * 0.6 * excess)

        # 2. Calling station -> cortar faroles dudosos, mantener apuestas de valor claras
        elif fold_rate is not None and fold_rate < 0.25:
            deficit = min(1.0, (0.25 - fold_rate) / 0.25)
            if total_raise_prob < 0.65:
                mult[ACT_RAISE_HALF] *= max(0.55, 1.0 - s * 1.1 * deficit)
                mult[ACT_RAISE_POT] *= max(0.55, 1.0 - s * 1.1 * deficit)
                mult[ACT_CHECK_CALL] *= 1.0 + s * 0.7 * deficit

        # 3. Rival maníaco / abusa de All-in -> cazar faroles (menos Fold, más Call)
        if agg > 0.65 or allin > 0.25:
            excess = max(
                min(1.0, max(0.0, agg - 0.65) / 0.30),
                min(1.0, max(0.0, allin - 0.25) / 0.35),
            )
            if to_call > 0.0:
                mult[ACT_FOLD] *= max(0.55, 1.0 - s * 1.2 * excess)
                mult[ACT_CHECK_CALL] *= 1.0 + s * 1.3 * excess

        # 4. Rival muy pasivo -> respetar cuando decide apostar fuerte
        elif agg < 0.25 and to_call > 0.0:
            deficit = min(1.0, (0.25 - agg) / 0.25)
            mult[ACT_FOLD] *= 1.0 + s * 0.9 * deficit
            mult[ACT_ALL_IN] *= max(0.60, 1.0 - s * 1.0 * deficit)

        # Mantener intactas las restricciones de acciones ilegales y renormalizar
        adjusted = p * mult
        total = adjusted.sum()
        if total <= 0.0 or not np.isfinite(total):
            return probs
        return adjusted / total

    def step(self, state: dict):
        action, _ = self.eval_step(state)
        return action

    def eval_step(self, state: dict):
        raw = state.get("raw_obs", {})
        n_pub, my_chips, opp_chips, to_call = self._update_memory(raw)

        # Reutilizar la extracción de 116 features del agente base
        obs = state.get("_rich_obs")
        if obs is None:
            obs = extract_rich_obs(state)

        inner = self.base.agent
        if hasattr(inner, "_act") and inner.evaluate_with == "average_policy":
            base_probs = np.asarray(inner._act(obs), dtype=np.float64)

            # Enmascarar acciones ilegales antes de ajustar probabilidades
            legal_keys = list(state["legal_actions"].keys())
            mask = np.zeros_like(base_probs, dtype=np.float64)
            mask[legal_keys] = 1.0
            masked_probs = base_probs * mask
            total = masked_probs.sum()
            if total > 0.0 and np.isfinite(total):
                masked_probs /= total
            else:
                masked_probs = mask / max(1.0, mask.sum())

            final_probs = self._adjust_probs(masked_probs, to_call)
            action = int(np.random.choice(len(final_probs), p=final_probs))

            raw_legal = state.get("raw_legal_actions")
            if raw_legal is not None and len(raw_legal) == len(legal_keys):
                probs_info = {
                    raw_legal[i]: float(final_probs[legal_keys[i]])
                    for i in range(len(legal_keys))
                }
            else:
                probs_info = {k: float(final_probs[k]) for k in legal_keys}
            info = {"probs": probs_info}
        else:
            action, info = self.base.eval_step(state)

        # Marcar chequeo de fold si apostamos sin dejar a nadie all-in antes del River
        if action in (ACT_RAISE_HALF, ACT_RAISE_POT) and n_pub < 5 and my_chips < 60.0 and opp_chips < 60.0:
            self._pending_bet_check = True

        return action, info