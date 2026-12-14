"""Agente estadístico Monte Carlo + EV para RLCard No-Limit Hold'em (2 jugadores).

Dos modos con las mismas simulaciones y reglas de apuestas:
- allow_bluff=False: solo invierte si P(victoria) > win_threshold y EV > 0.
- allow_bluff=True: maximiza EV, incluyendo una estimación de fold equity.
No utiliza información privada, memoria del rival ni entrenamiento. El EV
aproxima una decisión seguida de showdown, no una solución Nash.
"""

from collections import Counter
import random

from treys import Card, Evaluator


# Acciones de RLCard no-limit-holdem (las mismas que usa NFSP).
ACT_FOLD = 0
ACT_CHECK_CALL = 1
ACT_RAISE_HALF = 2
ACT_RAISE_POT = 3
ACT_ALL_IN = 4

_RANKS = "23456789TJQKA"
_SUITS = "SHDC"
_DECK = {
    suit + rank: Card.new(rank + suit.lower())
    for suit in _SUITS
    for rank in _RANKS
}
_CARD_DATA = {
    card: (_RANKS.index(key[1]) + 2, key[0])
    for key, card in _DECK.items()
}


def to_treys(card):
    """Convierte una carta RLCard (ej. 'SA', 'HT') al entero de Treys."""
    if hasattr(card, "get_index"):
        card = card.get_index()
    elif hasattr(card, "suit") and hasattr(card, "rank"):
        card = str(card.suit) + str(card.rank)
    key = str(card).strip().upper().replace("10", "T")
    try:
        return _DECK[key]
    except KeyError:
        raise ValueError(f"Carta RLCard inválida: {card!r}") from None


class MonteCarloAgent:
    """Agente heads-up compatible con env.set_agents() de RLCard.

    simulations: cantidad de escenarios por decisión.
    seed: semilla opcional para reproducir experimentos.
    allow_bluff: activa el modelo de retirada del rival (False por defecto).
    win_threshold: umbral de victoria estricta en el modo puro (0.5 por defecto).
    fold_equity: componente base del modelo de retirada (solo modo con faroles).
    initial_stack: fichas iniciales por jugador si raw_obs no incluye stakes.
    """

    def __init__(self, num_actions=5, simulations=1000, seed=None,
                 fold_equity=0.10, initial_stack=100, *,
                 allow_bluff=False, win_threshold=0.5):
        if num_actions != 5:
            raise ValueError("El agente requiere las 5 acciones de No-Limit Hold'em.")
        if not isinstance(simulations, int) or simulations <= 0:
            raise ValueError("simulations debe ser un entero positivo.")
        if not 0 <= fold_equity <= 0.5:
            raise ValueError("fold_equity debe estar entre 0 y 0.5.")
        if not isinstance(allow_bluff, bool):
            raise ValueError("allow_bluff debe ser booleano.")
        if not 0.5 <= win_threshold < 1.0:
            raise ValueError("win_threshold debe estar entre 0.5 y 1 (excluido).")
        if initial_stack <= 0:
            raise ValueError("initial_stack debe ser positivo.")
        self.num_actions = num_actions
        self.simulations = simulations
        self.allow_bluff = allow_bluff
        self.win_threshold = float(win_threshold)
        self.fold_equity = float(fold_equity)
        self.initial_stack = initial_stack
        self.use_raw = False
        self.rng = random.Random(seed)
        self.evaluator = Evaluator()

    @staticmethod
    def _preflop_strength(hand):
        """Puntuación heurística de fuerza: rango, pareja, palo y conexión.

        Solo se usa para modelar qué manos del rival igualarían una subida;
        la equity real estimada proviene de las simulaciones con Treys.
        """
        (r1, s1), (r2, s2) = (_CARD_DATA[c] for c in hand)
        high, low = max(r1, r2), min(r1, r2)
        if high == low:
            return 30 + 2 * high
        gap = high - low
        if high == 14:  # El as también puede conectar con 2, 3, 4 y 5.
            gap = min(gap, low - 1)
        return 2 * high + low + 2 * (s1 == s2) - max(0, gap - 1)

    def _simulate(self, hand, public_cards):
        """Devuelve (resultado al showdown, fuerza visible del rival) por muestra."""
        hero = [to_treys(c) for c in hand]
        board = [to_treys(c) for c in public_cards]
        if len(hero) != 2 or len(board) not in (0, 3, 4, 5):
            raise ValueError("Se requieren 2 cartas privadas y 0, 3, 4 o 5 públicas.")
        known = set(hero + board)
        if len(known) != len(hero) + len(board):
            raise ValueError("Hay cartas repetidas en el estado.")
        available = [c for c in _DECK.values() if c not in known]
        missing = 5 - len(board)
        samples = []
        # Una misma mano rival puede aparecer en varias simulaciones.
        strengths = {}
        hero_river = self.evaluator.evaluate(hero, board) if missing == 0 else None

        for _ in range(self.simulations):
            drawn = self.rng.sample(available, 2 + missing)
            opponent = drawn[:2]
            complete_board = board + drawn[2:]
            hero_rank = (hero_river if hero_river is not None else
                         self.evaluator.evaluate(hero, complete_board))
            opp_rank = self.evaluator.evaluate(opponent, complete_board)
            # En Treys, un ranking menor significa una mano mejor.
            result = 1.0 if hero_rank < opp_rank else 0.5 if hero_rank == opp_rank else 0.0

            key = tuple(sorted(opponent))
            if self.allow_bluff and key not in strengths:
                # No se utilizan cartas comunitarias futuras para decidir
                # qué manos del rival tenderían a igualar una subida.
                if not board:
                    strengths[key] = self._preflop_strength(opponent)
                elif missing == 0:
                    strengths[key] = -opp_rank
                else:
                    strengths[key] = -self.evaluator.evaluate(opponent, board)
            samples.append((result, strengths.get(key, 0)))
        return samples

    def estimate_equity(self, hand, public_cards):
        """Equity = (victorias + 0.5 * empates) / simulaciones."""
        samples = self._simulate(hand, public_cards)
        return sum(result for result, _ in samples) / len(samples)

    @staticmethod
    def _strength_percentiles(samples):
        """Percentil de cada fuerza simulada; los empates comparten posición."""
        counts = Counter(strength for _, strength in samples)
        percentiles = {}
        previous = 0
        for strength in sorted(counts):
            count = counts[strength]
            percentiles[strength] = (previous + count / 2) / len(samples)
            previous += count
        return percentiles

    def calculate_ev(self, state, samples):
        """Calcula el EV de cada acción legal, en fichas, respecto de fold.

        En modo puro f=0; en modo con faroles f depende de la mano
        simulada del rival y de sus pot odds. El EV por escenario es
        f * pot + (1-f) * (resultado * pozo_final - costo).
        No modela resubidas ni apuestas en rondas posteriores.
        """
        raw = state["raw_obs"]
        legal = list(state["legal_actions"])
        contributions = raw["all_chips"]
        if len(contributions) != 2:
            raise ValueError("Este agente solo admite dos jugadores.")
        my_chips = float(raw["my_chips"])
        pot = float(sum(contributions))
        opp_chips = pot - my_chips
        to_call = max(0.0, opp_chips - my_chips)

        # RLCard proporciona stacks públicos en raw_obs. El proyecto usa
        # 100 fichas iniciales por jugador y stacks iniciales iguales.
        if "stakes" in raw and "current_player" in raw:
            player = int(raw["current_player"])
            my_stack = float(raw["stakes"][player])
            opp_stack = float(raw["stakes"][1 - player])
        else:
            my_stack = max(0.0, self.initial_stack - my_chips)
            opp_stack = max(0.0, self.initial_stack - opp_chips)
        if abs((my_chips + my_stack) - (opp_chips + opp_stack)) > 1e-8:
            raise ValueError("El modelo requiere stacks iniciales iguales.")

        equity = sum(result for result, _ in samples) / len(samples)
        percentiles = self._strength_percentiles(samples) if self.allow_bluff else {}
        evs = {}
        fold_probs = {}
        costs = {}
        raise_amounts = {
            ACT_RAISE_HALF: float(int(pot / 2)),
            ACT_RAISE_POT: pot,
            ACT_ALL_IN: my_stack,
        }
        for action in legal:
            if action == ACT_FOLD:
                costs[action] = evs[action] = 0.0
            elif action == ACT_CHECK_CALL:
                cost = min(to_call, my_stack)
                costs[action] = cost
                evs[action] = equity * (pot + cost) - cost
            elif action in raise_amounts:
                # En RLCard, pot/2 y pot son el aporte total adicional,
                # NO una subida añadida después de pagar to_call.
                cost = min(raise_amounts[action], my_stack)
                opp_call = min(opp_stack, max(0.0, my_chips + cost - opp_chips))
                final_pot = pot + cost + opp_call
                if cost <= to_call or opp_call == 0:
                    cost = min(to_call, my_stack)
                    opp_call = 0.0
                    final_pot = pot + cost
                costs[action] = cost
                if not self.allow_bluff or opp_call == 0:
                    evs[action] = equity * final_pot - cost
                    fold_probs[action] = 0.0
                    continue

                # Supuesto explícito: una apuesta más cara respecto del pozo
                # induce más folds; las manos fuertes tienden a igualar más.
                opp_pot_odds = opp_call / final_pot
                target_fold = min(0.5, self.fold_equity + 0.5 * opp_pot_odds)
                expected = 0.0
                folds = 0.0
                for result, strength in samples:
                    p_fold = 2 * target_fold * (1 - percentiles[strength])
                    # Fold rival: ganamos el pozo existente. Call rival:
                    # cobramos nuestra fracción del pozo final menos el aporte.
                    expected += p_fold * pot + (1 - p_fold) * (result * final_pot - cost)
                    folds += p_fold
                evs[action] = expected / len(samples)
                fold_probs[action] = folds / len(samples)
            else:
                raise ValueError(f"Acción desconocida: {action}")
        return evs, fold_probs, costs

    def eval_step(self, state):
        """Selecciona la acción legal de mayor EV y devuelve diagnóstico RLCard."""
        raw = state["raw_obs"]
        legal = list(state["legal_actions"])
        if not legal:
            raise ValueError("No hay acciones legales en el estado.")
        samples = self._simulate(raw["hand"], raw["public_cards"])
        equity = sum(result for result, _ in samples) / len(samples)
        win_probability = sum(result == 1.0 for result, _ in samples) / len(samples)
        tie_probability = sum(result == 0.5 for result, _ in samples) / len(samples)
        evs, fold_probs, costs = self.calculate_ev(state, samples)

        # El modo puro no acepta inversiones con manos que no superan
        # el umbral de victoria, aunque las pot odds las hagan rentables.
        if self.allow_bluff:
            allowed = legal
        else:
            allowed = [a for a in legal if a == ACT_FOLD or
                       (a == ACT_CHECK_CALL and costs[a] == 0) or
                       (costs[a] > 0 and win_probability > self.win_threshold
                        and evs[a] > 0)]
        if not allowed:
            raise ValueError("No hay acciones legales compatibles con la política.")

        # En empate de EV se prefiere check/call, luego fold y después
        # las apuestas menores. Evita invertir fichas sin ventaja estimada.
        priority = {ACT_CHECK_CALL: 4, ACT_FOLD: 3, ACT_RAISE_HALF: 2,
                    ACT_RAISE_POT: 1, ACT_ALL_IN: 0}
        action = int(max(allowed, key=lambda a: (round(evs[a], 10), priority[a])))
        raw_legal = state.get("raw_legal_actions")
        labels = (raw_legal if raw_legal is not None and len(raw_legal) == len(legal)
                  else legal)
        info = {
            "probs": {label: float(a == action) for label, a in zip(labels, legal)},
            "equity": equity,
            "win_probability": win_probability,
            "tie_probability": tie_probability,
            "allow_bluff": self.allow_bluff,
            "allowed_actions": allowed,
            "ev": evs,
            "fold_equity": fold_probs,
            "simulations": self.simulations,
        }
        return action, info

    def step(self, state):
        """Interfaz de RLCard para seleccionar una acción durante una partida."""
        action, _ = self.eval_step(state)
        return action
