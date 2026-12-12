import argparse
import contextlib
import io
import math
import os
import warnings

warnings.filterwarnings("ignore", message="Unable to import Axes3D")

import pygame
from rlcard.agents import RandomAgent

import config
from src.env_setup import make_env
from src.agents.nfsp_agent import load_nfsp_agent
from src.agents.adaptive_nfsp import AdaptiveNFSPAgent

# --- Constantes visuales ---
WIDTH, HEIGHT = 1220, 740
FPS = 60

ACTION_LABELS = {
    0: "Retirarse",
    1: "Pasar / Igualar",
    2: "Subir ½ Pozo",
    3: "Subir Pozo",
    4: "All-in",
}

ACTION_COLORS = {
    0: (195, 62, 62),
    1: (55, 145, 210),
    2: (220, 155, 42),
    3: (228, 108, 38),
    4: (185, 55, 160),
}

# Paleta
BG_DARK     = (16, 20, 26)
PANEL_BG    = (25, 31, 40)
PANEL_EDGE  = (52, 62, 78)
FELT_DARK   = (18, 86, 52)
FELT_MID    = (24, 104, 64)
FELT_LINE   = (34, 128, 78)
WOOD_RIM    = (86, 52, 28)
WOOD_INNER  = (128, 80, 44)
TEXT_WHITE  = (242, 245, 249)
TEXT_MUTED  = (154, 168, 186)
GOLD        = (246, 202, 74)
GREEN_OK    = (74, 208, 122)
RED_BAD     = (236, 84, 84)


def ease_out_cubic(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 1.0 - (1.0 - t) ** 3


def ease_in_out_quad(t: float) -> float:
    t = max(0.0, min(1.0, t))
    return 2.0 * t * t if t < 0.5 else 1.0 - ((-2.0 * t + 2.0) ** 2) / 2.0


def lerp(a: float, b: float, t: float) -> float:
    return a + (b - a) * t


def resolve_model_path(model_arg: str) -> str:
    if model_arg == "latest":
        return os.path.join(config.MODELS_DIR, "nfsp_latest_deploy.pt")
    if model_arg == "best":
        return os.path.join(config.MODELS_DIR, "nfsp_best_deploy.pt")
    return model_arg


def parse_card(card):
    """Devuelve (suit, rank_display) desde un objeto Card de RLCard o string ('SA', 'HT')."""
    if hasattr(card, "suit") and hasattr(card, "rank"):
        suit, rank = str(card.suit).upper(), str(card.rank).upper()
    else:
        s = card.get_index() if hasattr(card, "get_index") else str(card)
        s = s.strip().upper()
        suit, rank = s[0], s[1:]
    if rank == "T":
        rank = "10"
    return suit, rank


def action_to_int(act) -> int:
    if hasattr(act, "value"):
        return int(act.value)
    if isinstance(act, str):
        mapping = {
            "fold": 0,
            "check_call": 1,
            "call": 1,
            "check": 1,
            "raise_half_pot": 2,
            "raise_pot": 3,
            "all_in": 4,
        }
        return mapping.get(act.lower(), 0)
    return int(act)


def draw_suit(surface, suit: str, cx: int, cy: int, size: int, color):
    """Dibuja picas, corazones, diamantes y tréboles en vector."""
    s = float(size)
    if suit == "D":
        pts = [(cx, cy - s), (cx + s * 0.74, cy), (cx, cy + s), (cx - s * 0.74, cy)]
        pygame.draw.polygon(surface, color, pts)
    elif suit == "H":
        r = max(2, int(s * 0.42))
        pygame.draw.circle(surface, color, (int(cx - s * 0.36), int(cy - s * 0.25)), r)
        pygame.draw.circle(surface, color, (int(cx + s * 0.36), int(cy - s * 0.25)), r)
        pts = [(cx - s * 0.76, cy - s * 0.12), (cx + s * 0.76, cy - s * 0.12), (cx, cy + s * 0.95)]
        pygame.draw.polygon(surface, color, pts)
    elif suit == "S":
        r = max(2, int(s * 0.38))
        pts = [(cx, cy - s * 0.95), (cx - s * 0.76, cy + s * 0.14), (cx + s * 0.76, cy + s * 0.14)]
        pygame.draw.polygon(surface, color, pts)
        pygame.draw.circle(surface, color, (int(cx - s * 0.35), int(cy + s * 0.22)), r)
        pygame.draw.circle(surface, color, (int(cx + s * 0.35), int(cy + s * 0.22)), r)
        stem = [(cx, cy + s * 0.15), (cx - s * 0.32, cy + s * 0.95), (cx + s * 0.32, cy + s * 0.95)]
        pygame.draw.polygon(surface, color, stem)
    else:
        r = max(2, int(s * 0.36))
        pygame.draw.circle(surface, color, (cx, int(cy - s * 0.40)), r)
        pygame.draw.circle(surface, color, (int(cx - s * 0.40), int(cy + s * 0.12)), r)
        pygame.draw.circle(surface, color, (int(cx + s * 0.40), int(cy + s * 0.12)), r)
        stem = [(cx, cy + s * 0.15), (cx - s * 0.30, cy + s * 0.95), (cx + s * 0.30, cy + s * 0.95)]
        pygame.draw.polygon(surface, color, stem)


def render_card_surface(w: int, h: int, card=None, face_up=True, fonts=None, dimmed=False):
    """Genera una superficie de carta lista para dibujar o escalar en un flip."""
    surf = pygame.Surface((w, h), pygame.SRCALPHA)
    rect = pygame.Rect(0, 0, w, h)

    if not face_up or card is None:
        pygame.draw.rect(surf, (32, 64, 126), rect, border_radius=8)
        pygame.draw.rect(surf, (232, 238, 246), rect, width=2, border_radius=8)
        inner = rect.inflate(-10, -10)
        pygame.draw.rect(surf, (52, 96, 178), inner, width=2, border_radius=5)
        # Motivo diagonal simple en el dorso
        pygame.draw.circle(surf, (76, 122, 206), rect.center, min(w, h) // 6, width=2)
    else:
        suit, rank = parse_card(card)
        color = (205, 36, 44) if suit in ("H", "D") else (24, 28, 36)
        pygame.draw.rect(surf, (249, 249, 246), rect, border_radius=8)
        pygame.draw.rect(surf, (182, 188, 198), rect, width=2, border_radius=8)

        rank_surf = fonts["card"].render(rank, True, color)
        surf.blit(rank_surf, (6, 4))
        draw_suit(surf, suit, 15, 31, 6, color)
        draw_suit(surf, suit, w // 2, h // 2 + 10, max(12, w // 4), color)

    if dimmed:
        veil = pygame.Surface((w, h), pygame.SRCALPHA)
        pygame.draw.rect(veil, (12, 16, 22, 135), rect, border_radius=8)
        surf.blit(veil, (0, 0))

    return surf


def draw_card(surface, x: int, y: int, w: int, h: int, card=None, face_up=True, fonts=None,
              scale_x: float = 1.0, dimmed: bool = False):
    draw_w = max(2, int(round(w * scale_x)))
    dx = x + (w - draw_w) // 2

    # Sombra suave
    shadow_rect = pygame.Rect(dx + 3, y + 4, draw_w, h)
    pygame.draw.rect(surface, (10, 24, 16), shadow_rect, border_radius=8)

    card_surf = render_card_surface(w, h, card=card, face_up=face_up, fonts=fonts, dimmed=dimmed)
    if draw_w != w:
        card_surf = pygame.transform.smoothscale(card_surf, (draw_w, h))
    surface.blit(card_surf, (dx, y))


def draw_chip_stack(surface, cx: int, cy: int, amount: float, color, font):
    """Dibuja una pequeña pila de fichas con el monto."""
    layers = 3 if amount >= 20 else (2 if amount >= 5 else 1)
    r = 14
    for i in range(layers):
        oy = cy - i * 4
        pygame.draw.circle(surface, (14, 18, 22), (cx + 2, oy + 3), r)
        pygame.draw.circle(surface, color, (cx, oy), r)
        pygame.draw.circle(surface, (245, 245, 245), (cx, oy), r, width=2)
        pygame.draw.circle(surface, (245, 245, 245), (cx, oy), r - 5, width=1)
    top_y = cy - (layers - 1) * 4
    lbl = font.render(f"{int(round(amount))}", True, TEXT_WHITE)
    surface.blit(lbl, lbl.get_rect(center=(cx, top_y)))


def build_agent(kind: str, model_path: str, device: str, num_actions: int):
    kind = kind.lower()
    if kind == "human":
        return None, "Humano (Tú)"
    if kind == "random":
        return RandomAgent(num_actions=num_actions), "Random"
    if kind == "nfsp":
        with contextlib.redirect_stdout(io.StringIO()):
            ag = load_nfsp_agent(model_path, device=device)
        return ag, "NFSP Puro"
    if kind == "adaptive":
        with contextlib.redirect_stdout(io.StringIO()):
            base = load_nfsp_agent(model_path, device=device)
        return AdaptiveNFSPAgent(base, window=100, exploit_strength=0.35), "NFSP Adaptativo"
    raise ValueError(f"Agente desconocido: {kind}. Usa: human, nfsp, adaptive, random")


class PokerGUI:
    def __init__(self, p0_kind: str, p1_kind: str, model_path: str, device: str, delay_ms: int, reveal: bool):
        pygame.init()
        pygame.display.set_caption("Poker IA — Visualizador Animado RLCard + Pygame")
        self.screen = pygame.display.set_mode((WIDTH, HEIGHT))
        self.clock = pygame.time.Clock()

        self.fonts = {
            "title": pygame.font.SysFont("dejavusans", 19, bold=True),
            "sub":   pygame.font.SysFont("dejavusans", 14, bold=True),
            "body":  pygame.font.SysFont("dejavusans", 13),
            "small": pygame.font.SysFont("dejavusans", 12),
            "card":  pygame.font.SysFont("dejavusans", 18, bold=True),
            "chip":  pygame.font.SysFont("dejavusans", 11, bold=True),
            "toast": pygame.font.SysFont("dejavusans", 15, bold=True),
        }

        self.env = make_env(seed=config.SEED + 123)
        ag0, name0 = build_agent(p0_kind, model_path, device, self.env.num_actions)
        ag1, name1 = build_agent(p1_kind, model_path, device, self.env.num_actions)

        self.agents = [ag0, ag1]
        self.names = [name0, name1]
        self.has_human = (ag0 is None or ag1 is None)

        self.delay_ms = delay_ms
        self.hand_pause_ms = 2600
        self.paused = False
        self.reveal_all = reveal if not self.has_human else False

        # Coordenadas clave de la mesa
        self.table_cx = 456
        self.deck_pos = (102, 280)
        self.pot_pos = (self.table_cx, 236)
        self.p1_box_center = (self.table_cx, 76)
        self.p0_box_center = (self.table_cx, 588)

        # Estadísticas de sesión
        self.hand_num = 0
        self.total_bb = [0.0, 0.0]
        self.wins = [0, 0]

        # Estado de la mano actual
        self.state = None
        self.player_id = 0
        self.hand_over = False
        self.folded_player = None
        self.winner_player = None
        self.known_pub_count = 0
        self.last_payoffs = [0.0, 0.0]
        self.last_actions = ["", ""]
        self.last_ai_probs = None
        self.last_ai_actor = ""
        self.action_log = []
        self.next_step_time = 0
        self.hand_end_time = 0

        # Colas de animaciones activas
        self.card_anims = []
        self.chip_anims = []
        self.player_toasts = [None, None]
        self.street_banner = None

        # Botones interactivos para modo humano
        self.action_buttons = []
        btn_w, btn_h, gap = 148, 46, 12
        start_x = 56
        btn_y = HEIGHT - 66
        for act_id in range(5):
            rect = pygame.Rect(start_x + act_id * (btn_w + gap), btn_y, btn_w, btn_h)
            self.action_buttons.append((act_id, rect))

        self.start_new_hand()

    def anim_scale(self) -> float:
        """Acelera levemente las animaciones si el usuario sube la velocidad con '+'."""
        return min(1.0, max(0.35, self.delay_ms / 650.0))

    def get_player_card_rect(self, pid: int, idx: int) -> pygame.Rect:
        cw, ch = 64, 90
        cx = self.table_cx
        start_x = cx - cw - 6
        x = start_x + idx * (cw + 12)
        y = 122 if pid == 1 else 450
        return pygame.Rect(x, y, cw, ch)

    def get_public_card_rect(self, idx: int) -> pygame.Rect:
        cw, ch, gap = 72, 102, 10
        total_w = 5 * cw + 4 * gap
        sx = self.table_cx - total_w // 2
        return pygame.Rect(sx + idx * (cw + gap), 270, cw, ch)

    def spawn_card_anim(self, slot_key, start_xy, end_rect: pygame.Rect, card, face_up: bool,
                        delay_offset: int = 0, duration: int = 340, flip_on_land: bool = False):
        now = pygame.time.get_ticks()
        scale = self.anim_scale()
        self.card_anims.append({
            "slot_key": slot_key,
            "start": start_xy,
            "end": (end_rect.x, end_rect.y),
            "w": end_rect.w,
            "h": end_rect.h,
            "card": card,
            "face_up": face_up,
            "flip_on_land": flip_on_land,
            "start_time": now + int(delay_offset * scale),
            "duration": max(110, int(duration * scale)),
        })

    def spawn_chip_anim(self, start_xy, end_xy, amount: float, color, delay_offset: int = 0, duration: int = 340):
        if amount <= 0:
            return
        now = pygame.time.get_ticks()
        scale = self.anim_scale()
        self.chip_anims.append({
            "start": start_xy,
            "end": end_xy,
            "amount": amount,
            "color": color,
            "start_time": now + int(delay_offset * scale),
            "duration": max(120, int(duration * scale)),
        })

    def set_player_toast(self, pid: int, text: str, color):
        self.player_toasts[pid] = {
            "text": text,
            "color": color,
            "start_time": pygame.time.get_ticks(),
        }

    def show_street_banner(self, text: str, color=GOLD):
        self.street_banner = {
            "text": text,
            "color": color,
            "start_time": pygame.time.get_ticks(),
            "duration": max(550, int(900 * self.anim_scale())),
        }

    def has_blocking_animations(self) -> bool:
        now = pygame.time.get_ticks()
        for a in self.card_anims:
            if now < a["start_time"] + a["duration"]:
                return True
        for c in self.chip_anims:
            if now < c["start_time"] + c["duration"]:
                return True
        return False

    def cleanup_animations(self):
        now = pygame.time.get_ticks()
        self.card_anims = [a for a in self.card_anims if now < a["start_time"] + a["duration"]]
        self.chip_anims = [c for c in self.chip_anims if now < c["start_time"] + c["duration"]]
        if self.street_banner is not None:
            if now >= self.street_banner["start_time"] + self.street_banner["duration"]:
                self.street_banner = None

    def is_card_visible_for(self, pid: int) -> bool:
        return self.reveal_all or self.hand_over or (self.agents[pid] is None)

    def start_new_hand(self):
        self.hand_num += 1
        self.state, self.player_id = self.env.reset()
        self.hand_over = False
        self.folded_player = None
        self.winner_player = None
        self.known_pub_count = 0
        self.last_payoffs = [0.0, 0.0]
        self.last_actions = ["", ""]
        self.card_anims.clear()
        self.chip_anims.clear()
        self.player_toasts = [None, None]

        self.action_log.append(f"--- Mano #{self.hand_num} ---")
        self.action_log = self.action_log[-13:]

        # Animar reparto de 2 cartas a cada jugador desde el mazo (intercaladas como en mesa real)
        p0_cards = self.get_player_cards(0)
        p1_cards = self.get_player_cards(1)
        deal_order = [(0, 0, p0_cards), (1, 0, p1_cards), (0, 1, p0_cards), (1, 1, p1_cards)]
        for step_idx, (pid, card_idx, cards) in enumerate(deal_order):
            c = cards[card_idx] if card_idx < len(cards) else None
            rect = self.get_player_card_rect(pid, card_idx)
            show = self.is_card_visible_for(pid)
            self.spawn_card_anim(
                slot_key=("p", pid, card_idx),
                start_xy=self.deck_pos,
                end_rect=rect,
                card=c,
                face_up=show,
                delay_offset=step_idx * 95,
                duration=300,
                flip_on_land=show,
            )

        # Animar fichas de las ciegas hacia el pozo
        _, in_chips, _ = self.get_chips_info()
        if in_chips[0] > 0:
            self.spawn_chip_anim((self.table_cx, 535), self.pot_pos, in_chips[0], (60, 150, 215), delay_offset=120, duration=320)
        if in_chips[1] > 0:
            self.spawn_chip_anim((self.table_cx, 128), self.pot_pos, in_chips[1], (60, 150, 215), delay_offset=180, duration=320)

        self.show_street_banner(f"MANO #{self.hand_num} — PRE-FLOP", GOLD)
        self.next_step_time = pygame.time.get_ticks() + int(520 * self.anim_scale()) + self.delay_ms

    def get_legal_action_ids(self):
        if self.state is None or self.hand_over:
            return set()
        return {action_to_int(k) for k in self.state["legal_actions"].keys()}

    def get_street_name(self):
        pub = self.get_public_cards()
        if self.hand_over:
            return "SHOWDOWN" if self.folded_player is None else "FOLD"
        return {0: "PRE-FLOP", 3: "FLOP", 4: "TURN", 5: "RIVER"}.get(len(pub), "EN JUEGO")

    def get_player_cards(self, pid: int):
        try:
            return list(self.env.game.players[pid].hand)
        except Exception:
            if pid == self.player_id and self.state:
                return list(self.state.get("raw_obs", {}).get("hand", []))
            return []

    def get_public_cards(self):
        try:
            return list(self.env.game.public_cards)
        except Exception:
            if self.state:
                return list(self.state.get("raw_obs", {}).get("public_cards", []))
            return []

    def get_chips_info(self):
        try:
            p0, p1 = self.env.game.players[0], self.env.game.players[1]
            in_chips = [float(p0.in_chips), float(p1.in_chips)]
            rem_chips = [float(p0.remained_chips), float(p1.remained_chips)]
            pot = sum(in_chips)
            return pot, in_chips, rem_chips
        except Exception:
            raw = self.state.get("raw_obs", {}) if self.state else {}
            all_c = [float(x) for x in raw.get("all_chips", [0.0, 0.0])]
            return sum(all_c), all_c, [max(0.0, 100.0 - c) for c in all_c]

    def apply_action(self, act_id: int, info=None):
        actor = self.player_id
        _, old_in_chips, _ = self.get_chips_info()

        # Guardar distribución de probabilidades si la IA la entregó
        if info and isinstance(info, dict) and "probs" in info and info["probs"]:
            probs_arr = [0.0] * 5
            for k, v in info["probs"].items():
                idx = action_to_int(k)
                if 0 <= idx < 5:
                    probs_arr[idx] = float(v)
            self.last_ai_probs = probs_arr
            self.last_ai_actor = f"P{actor} ({self.names[actor]})"

        self.state, self.player_id = self.env.step(act_id)
        pot_after, new_in_chips, _ = self.get_chips_info()
        added_chips = max(0.0, new_in_chips[actor] - old_in_chips[actor])

        # Etiqueta precisa diferenciando Check vs Call y mostrando fichas agregadas
        if act_id == 0:
            nice_label = "FOLD"
            self.folded_player = actor
        elif act_id == 1:
            nice_label = "CHECK" if added_chips <= 0.01 else f"CALL (+{int(round(added_chips))})"
        elif act_id == 2:
            nice_label = f"RAISE ½ POZO (+{int(round(added_chips))})"
        elif act_id == 3:
            nice_label = f"RAISE POZO (+{int(round(added_chips))})"
        else:
            nice_label = f"ALL-IN! (+{int(round(added_chips))})"

        self.last_actions[actor] = nice_label
        self.set_player_toast(actor, nice_label, ACTION_COLORS.get(act_id, GOLD))
        self.action_log.append(f"P{actor}: {nice_label}")
        self.action_log = self.action_log[-13:]

        # Animar fichas volando desde el jugador hacia el pozo
        if added_chips > 0.01:
            start_xy = (self.table_cx, 530) if actor == 0 else (self.table_cx, 134)
            self.spawn_chip_anim(start_xy, self.pot_pos, added_chips, ACTION_COLORS.get(act_id, GOLD), duration=320)

        # Animar nuevas cartas comunitarias si avanzó la calle (Flop, Turn, River)
        pub_cards = self.get_public_cards()
        extra_wait = 0
        if len(pub_cards) > self.known_pub_count:
            new_count = len(pub_cards) - self.known_pub_count
            for k, idx in enumerate(range(self.known_pub_count, len(pub_cards))):
                rect = self.get_public_card_rect(idx)
                self.spawn_card_anim(
                    slot_key=("pub", idx),
                    start_xy=self.deck_pos,
                    end_rect=rect,
                    card=pub_cards[idx],
                    face_up=True,
                    delay_offset=180 + k * 115,
                    duration=340,
                    flip_on_land=True,
                )
            self.known_pub_count = len(pub_cards)
            street_lbl = {3: "FLOP", 4: "TURN", 5: "RIVER"}.get(len(pub_cards), "")
            if street_lbl:
                self.show_street_banner(street_lbl, GOLD)
            extra_wait = int((220 + new_count * 120) * self.anim_scale())

        now = pygame.time.get_ticks()
        if self.env.is_over():
            self.hand_over = True
            payoffs = self.env.get_payoffs()
            self.last_payoffs = [float(payoffs[0]), float(payoffs[1])]
            self.total_bb[0] += self.last_payoffs[0]
            self.total_bb[1] += self.last_payoffs[1]

            if self.last_payoffs[0] > 0:
                self.wins[0] += 1
                self.winner_player = 0
                self.action_log.append(f"=> Gana P0 (+{self.last_payoffs[0]:.1f} BB)")
                self.spawn_chip_anim(self.pot_pos, (self.table_cx, 540), max(1.0, pot_after), GOLD, delay_offset=280, duration=460)
            elif self.last_payoffs[1] > 0:
                self.wins[1] += 1
                self.winner_player = 1
                self.action_log.append(f"=> Gana P1 (+{self.last_payoffs[1]:.1f} BB)")
                self.spawn_chip_anim(self.pot_pos, (self.table_cx, 126), max(1.0, pot_after), GOLD, delay_offset=280, duration=460)
            else:
                self.winner_player = None
                self.action_log.append("=> Empate (0.0 BB)")
                self.spawn_chip_anim(self.pot_pos, (self.table_cx, 540), max(1.0, pot_after / 2), GOLD, delay_offset=280, duration=420)
                self.spawn_chip_anim(self.pot_pos, (self.table_cx, 126), max(1.0, pot_after / 2), GOLD, delay_offset=280, duration=420)

            # Si hubo Showdown y había cartas ocultas, animar su volteo en el lugar
            if self.folded_player is None and not self.reveal_all:
                for pid in (0, 1):
                    if self.agents[pid] is not None:
                        cards = self.get_player_cards(pid)
                        for i, c in enumerate(cards[:2]):
                            rect = self.get_player_card_rect(pid, i)
                            self.spawn_card_anim(
                                slot_key=("p", pid, i),
                                start_xy=(rect.x, rect.y),
                                end_rect=rect,
                                card=c,
                                face_up=True,
                                delay_offset=100 + i * 70,
                                duration=280,
                                flip_on_land=True,
                            )

            self.action_log = self.action_log[-13:]
            self.hand_end_time = now + extra_wait
        else:
            self.next_step_time = now + self.delay_ms + extra_wait

    def step_ai_once(self):
        if self.hand_over:
            self.start_new_hand()
            return
        agent = self.agents[self.player_id]
        if agent is None:
            return
        action, info = agent.eval_step(self.state)
        self.apply_action(action_to_int(action), info)

    def handle_events(self):
        for event in pygame.event.get():
            if event.type == pygame.QUIT:
                return False

            if event.type == pygame.KEYDOWN:
                if event.key == pygame.K_ESCAPE:
                    return False
                elif event.key == pygame.K_SPACE:
                    if self.hand_over:
                        self.start_new_hand()
                    else:
                        self.paused = not self.paused
                elif event.key == pygame.K_RETURN and self.hand_over:
                    self.start_new_hand()
                elif event.key == pygame.K_RIGHT and self.paused and not self.has_blocking_animations():
                    self.step_ai_once()
                elif event.key == pygame.K_h and not self.has_human:
                    self.reveal_all = not self.reveal_all
                elif event.key in (pygame.K_PLUS, pygame.K_EQUALS, pygame.K_KP_PLUS):
                    self.delay_ms = max(120, self.delay_ms - 150)
                elif event.key in (pygame.K_MINUS, pygame.K_KP_MINUS):
                    self.delay_ms = min(2500, self.delay_ms + 150)
                elif self.agents[self.player_id] is None and not self.hand_over and not self.has_blocking_animations():
                    key_map = {
                        pygame.K_1: 0, pygame.K_2: 1, pygame.K_3: 2,
                        pygame.K_4: 3, pygame.K_5: 4,
                    }
                    if event.key in key_map:
                        act = key_map[event.key]
                        if act in self.get_legal_action_ids():
                            self.apply_action(act)

            if event.type == pygame.MOUSEBUTTONDOWN and event.button == 1:
                if self.hand_over:
                    self.start_new_hand()
                elif self.agents[self.player_id] is None and not self.has_blocking_animations():
                    legal = self.get_legal_action_ids()
                    for act_id, rect in self.action_buttons:
                        if act_id in legal and rect.collidepoint(event.pos):
                            self.apply_action(act_id)
                            break
        return True

    def update(self):
        self.cleanup_animations()
        now = pygame.time.get_ticks()
        if self.paused:
            return
        if self.has_blocking_animations():
            return
        if self.hand_over:
            if not self.has_human and now - self.hand_end_time >= self.hand_pause_ms:
                self.start_new_hand()
            return
        if self.agents[self.player_id] is not None and now >= self.next_step_time:
            self.step_ai_once()

    def draw_deck(self):
        dx, dy = self.deck_pos
        cw, ch = 64, 90
        # 4 cartas apiladas con pequeño desplazamiento para dar volumen al mazo
        for i in range(4, 0, -1):
            r = pygame.Rect(dx - i * 2, dy + i * 2, cw, ch)
            pygame.draw.rect(self.screen, (22, 46, 92), r, border_radius=8)
            pygame.draw.rect(self.screen, (190, 200, 215), r, width=1, border_radius=8)
        draw_card(self.screen, dx, dy, cw, ch, card=None, face_up=False, fonts=self.fonts)
        lbl = self.fonts["small"].render("MAZO", True, (165, 205, 180))
        self.screen.blit(lbl, lbl.get_rect(center=(dx + cw // 2, dy + ch + 16)))

    def draw_player_box(self, pid: int, active_slots: set):
        _, in_chips, rem_chips = self.get_chips_info()
        is_turn = (not self.hand_over) and (self.player_id == pid)
        is_winner = self.hand_over and (self.winner_player == pid)
        is_folded = (self.folded_player == pid)

        cx, cy = self.p0_box_center if pid == 0 else self.p1_box_center
        box = pygame.Rect(0, 0, 344, 74)
        box.center = (cx, cy)

        # Brillo pulsante cuando es el turno del jugador
        if is_turn:
            pulse = 0.5 + 0.5 * math.sin(pygame.time.get_ticks() * 0.008)
            glow_rect = box.inflate(8, 8)
            glow_col = (int(190 + 55 * pulse), int(155 + 45 * pulse), 45)
            pygame.draw.rect(self.screen, glow_col, glow_rect, width=3, border_radius=14)
        elif is_winner:
            pygame.draw.rect(self.screen, GREEN_OK, box.inflate(8, 8), width=3, border_radius=14)

        border_col = GREEN_OK if is_winner else (GOLD if is_turn else (RED_BAD if is_folded else PANEL_EDGE))
        pygame.draw.rect(self.screen, PANEL_BG, box, border_radius=12)
        pygame.draw.rect(self.screen, border_col, box, width=2, border_radius=12)

        # Nombre y marcador total
        title = f"P{pid}: {self.names[pid]}"
        self.screen.blit(self.fonts["sub"].render(title, True, TEXT_WHITE), (box.x + 14, box.y + 9))
        bb_col = GREEN_OK if self.total_bb[pid] >= 0 else RED_BAD
        score_s = self.fonts["sub"].render(f"{self.total_bb[pid]:+.1f} BB", True, bb_col)
        self.screen.blit(score_s, (box.right - score_s.get_width() - 14, box.y + 9))

        # Stack y apuesta actual
        chips_txt = f"Stack: {rem_chips[pid]:.0f}   |   Apostado: {in_chips[pid]:.0f}"
        self.screen.blit(self.fonts["body"].render(chips_txt, True, TEXT_MUTED), (box.x + 14, box.y + 32))

        # Estado / última acción
        if is_winner:
            st_txt, st_col = f"GANADOR (+{self.last_payoffs[pid]:.1f} BB)", GREEN_OK
        elif is_folded:
            st_txt, st_col = "RETIRADO (FOLD)", RED_BAD
        elif is_turn:
            st_txt = "TU TURNO — Elige abajo" if self.agents[pid] is None else "Pensando jugada..."
            st_col = GOLD
        else:
            st_txt = self.last_actions[pid] or "Esperando..."
            st_col = TEXT_WHITE
        self.screen.blit(self.fonts["small"].render(st_txt, True, st_col), (box.x + 14, box.y + 52))

        # Cartas del jugador (se ocultan si todavía están volando desde el mazo)
        cards = self.get_player_cards(pid)
        show_cards = self.is_card_visible_for(pid)
        for i in range(2):
            if ("p", pid, i) in active_slots:
                continue
            rect = self.get_player_card_rect(pid, i)
            c = cards[i] if i < len(cards) else None
            draw_card(self.screen, rect.x, rect.y, rect.w, rect.h, c, face_up=show_cards, fonts=self.fonts, dimmed=is_folded)

        # Pila de fichas del jugador en el tapete si tiene fichas en el pozo
        if in_chips[pid] > 0:
            chip_x = self.table_cx - 122
            chip_y = 496 if pid == 0 else 166
            draw_chip_stack(self.screen, chip_x, chip_y, in_chips[pid], (48, 128, 198), self.fonts["chip"])

        # Globo flotante con la última jugada del jugador
        toast = self.player_toasts[pid]
        if toast is not None:
            age = pygame.time.get_ticks() - toast["start_time"]
            pop = min(1.0, age / 150.0)
            offset_y = int((1.0 - ease_out_cubic(pop)) * 14)
            tx = self.table_cx + 158
            ty = (494 if pid == 0 else 166) - offset_y
            txt_surf = self.fonts["toast"].render(toast["text"], True, TEXT_WHITE)
            pill = txt_surf.get_rect(center=(tx, ty)).inflate(22, 12)
            pygame.draw.rect(self.screen, (14, 24, 18), pill.move(2, 3), border_radius=14)
            pygame.draw.rect(self.screen, toast["color"], pill, border_radius=14)
            pygame.draw.rect(self.screen, TEXT_WHITE, pill, width=2, border_radius=14)
            self.screen.blit(txt_surf, txt_surf.get_rect(center=pill.center))

    def draw_animations(self):
        now = pygame.time.get_ticks()

        # Cartas volando o volteándose
        for anim in self.card_anims:
            if now < anim["start_time"]:
                continue
            raw_t = (now - anim["start_time"]) / float(anim["duration"])
            t = ease_out_cubic(raw_t)
            # Pequeño arco parabólico para que se sienta deslizada con naturalidad
            arc = -math.sin(raw_t * math.pi) * 18.0
            x = int(lerp(anim["start"][0], anim["end"][0], t))
            y = int(lerp(anim["start"][1], anim["end"][1], t) + arc)

            scale_x = 1.0
            face_up = anim["face_up"]
            if anim["flip_on_land"]:
                if raw_t < 0.55:
                    face_up = False
                    scale_x = 1.0
                elif raw_t < 0.77:
                    face_up = False
                    scale_x = max(0.08, 1.0 - (raw_t - 0.55) / 0.22)
                else:
                    face_up = True
                    scale_x = max(0.08, (raw_t - 0.77) / 0.23)

            draw_card(
                self.screen, x, y, anim["w"], anim["h"],
                card=anim["card"], face_up=face_up, fonts=self.fonts, scale_x=scale_x,
            )

        # Fichas volando hacia el pozo o hacia el ganador
        for chip in self.chip_anims:
            if now < chip["start_time"]:
                continue
            raw_t = (now - chip["start_time"]) / float(chip["duration"])
            t = ease_in_out_quad(raw_t)
            cx = int(lerp(chip["start"][0], chip["end"][0], t))
            cy = int(lerp(chip["start"][1], chip["end"][1], t))
            draw_chip_stack(self.screen, cx, cy, chip["amount"], chip["color"], self.fonts["chip"])

    def draw_side_panel(self):
        panel = pygame.Rect(878, 16, WIDTH - 894, HEIGHT - 32)
        pygame.draw.rect(self.screen, PANEL_BG, panel, border_radius=12)
        pygame.draw.rect(self.screen, PANEL_EDGE, panel, width=2, border_radius=12)

        x = panel.x + 16
        y = panel.y + 14

        # 1. Estadísticas de sesión
        self.screen.blit(self.fonts["title"].render("Panel de Telemetría", True, TEXT_WHITE), (x, y))
        y += 30
        hands_done = max(1, self.hand_num - (0 if self.hand_over else 1))
        bb100_p0 = (self.total_bb[0] / hands_done) * 100.0
        self.screen.blit(self.fonts["body"].render(f"Mano #{self.hand_num}  |  Calle: {self.get_street_name()}", True, GOLD), (x, y))
        y += 22
        self.screen.blit(self.fonts["body"].render(f"Victorias P0 / P1: {self.wins[0]} / {self.wins[1]}", True, TEXT_MUTED), (x, y))
        y += 22
        self.screen.blit(self.fonts["body"].render(f"Rendimiento P0: {bb100_p0:+.1f} BB/100", True, GREEN_OK if bb100_p0 >= 0 else RED_BAD), (x, y))
        y += 28

        # 2. Probabilidades en vivo de la red neuronal
        pygame.draw.line(self.screen, PANEL_EDGE, (x, y), (panel.right - 16, y), 1)
        y += 10
        header = f"Decisión IA: {self.last_ai_actor or '-'}"
        self.screen.blit(self.fonts["sub"].render(header, True, TEXT_WHITE), (x, y))
        y += 24

        probs = self.last_ai_probs or [0.0] * 5
        bar_max_w = panel.width - 138
        for idx in range(5):
            lbl = ACTION_LABELS[idx]
            p = probs[idx]
            self.screen.blit(self.fonts["small"].render(lbl, True, TEXT_MUTED), (x, y + 2))
            bar_bg = pygame.Rect(x + 92, y + 3, bar_max_w, 14)
            pygame.draw.rect(self.screen, (40, 48, 60), bar_bg, border_radius=4)
            if p > 0.005:
                fill_w = max(4, int(bar_max_w * p))
                pygame.draw.rect(self.screen, ACTION_COLORS[idx], (bar_bg.x, bar_bg.y, fill_w, 14), border_radius=4)
            pct = self.fonts["small"].render(f"{p * 100:4.1f}%", True, TEXT_WHITE)
            self.screen.blit(pct, (panel.right - 16 - pct.get_width(), y + 2))
            y += 23

        # 3. Perfil adaptativo (si hay un AdaptiveNFSPAgent en mesa)
        adaptive_ag = next((a for a in self.agents if isinstance(a, AdaptiveNFSPAgent)), None)
        if adaptive_ag is not None:
            y += 8
            pygame.draw.line(self.screen, PANEL_EDGE, (x, y), (panel.right - 16, y), 1)
            y += 10
            prof = adaptive_ag.get_opponent_profile()
            fold_val = prof["fold_to_bet_rate"]
            fold_str = f"{fold_val * 100:.1f}%" if fold_val is not None else "Midiendo..."
            self.screen.blit(self.fonts["sub"].render("Memoria del Rival (Adaptativo)", True, TEXT_WHITE), (x, y))
            y += 22
            lines = [
                f"Perfil: {prof['archetype']}",
                f"Manos: {prof['hands_seen']}  |  Confianza: {int(prof['confidence'] * 100)}%",
                f"Agresión: {prof['agg_rate'] * 100:.1f}%  |  All-in: {prof['allin_rate'] * 100:.1f}%",
                f"Fold ante apuesta: {fold_str}",
            ]
            for ln in lines:
                self.screen.blit(self.fonts["small"].render(ln, True, TEXT_MUTED), (x, y))
                y += 19

        # 4. Historial reciente
        y += 8
        pygame.draw.line(self.screen, PANEL_EDGE, (x, y), (panel.right - 16, y), 1)
        y += 10
        self.screen.blit(self.fonts["sub"].render("Historial reciente", True, TEXT_WHITE), (x, y))
        y += 22
        for entry in self.action_log[-11:]:
            col = GOLD if entry.startswith("---") else (GREEN_OK if entry.startswith("=>") else TEXT_MUTED)
            self.screen.blit(self.fonts["small"].render(entry[:40], True, col), (x, y))
            y += 18

        # Controles abajo
        ctrl_y = panel.bottom - 40
        ctrl1 = "Espacio: Pausar/Seguir  |  +/-: Velocidad"
        ctrl2 = "H: Ver/Ocultar cartas  |  Der: Paso" if not self.has_human else "Teclas 1-5 o Clic: Elegir jugada"
        self.screen.blit(self.fonts["small"].render(ctrl1, True, TEXT_MUTED), (x, ctrl_y))
        self.screen.blit(self.fonts["small"].render(ctrl2, True, TEXT_MUTED), (x, ctrl_y + 17))

    def draw(self):
        self.screen.fill(BG_DARK)
        active_slots = {a["slot_key"] for a in self.card_anims}

        # Mesa ovalada de póker
        table_rect = pygame.Rect(38, 102, 816, 466)
        pygame.draw.ellipse(self.screen, WOOD_RIM, table_rect)
        pygame.draw.ellipse(self.screen, WOOD_INNER, table_rect.inflate(-14, -14))
        pygame.draw.ellipse(self.screen, FELT_DARK, table_rect.inflate(-32, -32))
        pygame.draw.ellipse(self.screen, FELT_MID, table_rect.inflate(-58, -58))
        pygame.draw.ellipse(self.screen, FELT_LINE, table_rect.inflate(-76, -76), width=2)

        # Barra superior
        state_txt = "PAUSADO" if self.paused else f"Velocidad: {self.delay_ms} ms/jugada"
        top_surf = self.fonts["small"].render(f"Texas Hold'em No-Limit  |  {state_txt}", True, TEXT_MUTED)
        self.screen.blit(top_surf, (44, 12))

        # Mazo a la izquierda del tapete
        self.draw_deck()

        # Pozo central
        pot, _, _ = self.get_chips_info()
        pot_badge = pygame.Rect(0, 0, 214, 32)
        pot_badge.center = self.pot_pos
        pygame.draw.rect(self.screen, (14, 54, 34), pot_badge, border_radius=16)
        pygame.draw.rect(self.screen, GOLD, pot_badge, width=2, border_radius=16)
        pot_txt = self.fonts["sub"].render(f"POZO: {pot:.0f} fichas", True, GOLD)
        self.screen.blit(pot_txt, pot_txt.get_rect(center=pot_badge.center))

        # 5 espacios de cartas comunitarias
        pub_cards = self.get_public_cards()
        for i in range(5):
            rect = self.get_public_card_rect(i)
            pygame.draw.rect(self.screen, FELT_LINE, rect, width=2, border_radius=8)
            if i < len(pub_cards) and ("pub", i) not in active_slots:
                draw_card(self.screen, rect.x, rect.y, rect.w, rect.h, pub_cards[i], face_up=True, fonts=self.fonts)

        # Jugadores (P1 arriba, P0 abajo)
        self.draw_player_box(1, active_slots)
        self.draw_player_box(0, active_slots)

        # Animaciones activas por encima del tapete
        self.draw_animations()

        # Aviso breve de cambio de calle (PRE-FLOP / FLOP / TURN / RIVER)
        if self.street_banner is not None and not self.hand_over:
            age = pygame.time.get_ticks() - self.street_banner["start_time"]
            dur = self.street_banner["duration"]
            if age < dur:
                txt = self.fonts["sub"].render(self.street_banner["text"], True, self.street_banner["color"])
                pill = txt.get_rect(center=(self.table_cx, 404)).inflate(28, 12)
                pygame.draw.rect(self.screen, (16, 22, 28), pill, border_radius=14)
                pygame.draw.rect(self.screen, self.street_banner["color"], pill, width=2, border_radius=14)
                self.screen.blit(txt, txt.get_rect(center=pill.center))

        # Banner de fin de mano
        if self.hand_over and not self.has_blocking_animations():
            banner = pygame.Rect(0, 0, 446, 54)
            banner.center = (self.table_cx, 408)
            pygame.draw.rect(self.screen, (16, 20, 28), banner, border_radius=12)
            pygame.draw.rect(self.screen, GOLD, banner, width=2, border_radius=12)
            if self.last_payoffs[0] > 0:
                msg = f"Gana P0 ({self.names[0]}): +{self.last_payoffs[0]:.1f} BB"
            elif self.last_payoffs[1] > 0:
                msg = f"Gana P1 ({self.names[1]}): +{self.last_payoffs[1]:.1f} BB"
            else:
                msg = "Empate — Pozo dividido"
            t = self.fonts["title"].render(msg, True, GOLD)
            self.screen.blit(t, t.get_rect(center=banner.center))
            if self.has_human:
                sub = self.fonts["small"].render("Clic o Espacio/Enter para repartir la siguiente mano", True, TEXT_MUTED)
                self.screen.blit(sub, sub.get_rect(center=(self.table_cx, 446)))

        # Botones de acción en modo humano
        if self.has_human:
            is_human_turn = (
                not self.hand_over
                and not self.has_blocking_animations()
                and self.agents[self.player_id] is None
            )
            legal = self.get_legal_action_ids() if is_human_turn else set()
            mouse_pos = pygame.mouse.get_pos()
            for act_id, rect in self.action_buttons:
                enabled = act_id in legal
                base_col = ACTION_COLORS[act_id] if enabled else (42, 48, 56)
                if enabled and rect.collidepoint(mouse_pos):
                    base_col = tuple(min(255, c + 30) for c in base_col)
                pygame.draw.rect(self.screen, base_col, rect, border_radius=10)
                pygame.draw.rect(self.screen, TEXT_WHITE if enabled else (68, 76, 88), rect, width=2, border_radius=10)
                lbl = f"[{act_id + 1}] {ACTION_LABELS[act_id]}"
                txt = self.fonts["sub"].render(lbl, True, TEXT_WHITE if enabled else TEXT_MUTED)
                self.screen.blit(txt, txt.get_rect(center=rect.center))

        self.draw_side_panel()
        pygame.display.flip()

    def run(self):
        running = True
        while running:
            running = self.handle_events()
            self.update()
            self.draw()
            self.clock.tick(FPS)
        pygame.quit()


def main():
    parser = argparse.ArgumentParser(description="Visualizador Pygame animado para Poker IA (RLCard)")
    parser.add_argument("--p0", type=str, default="adaptive", choices=["human", "nfsp", "adaptive", "random"],
                        help="Jugador abajo (Seat 0). Usa 'human' para jugar tú mismo.")
    parser.add_argument("--p1", type=str, default="nfsp", choices=["nfsp", "adaptive", "random"],
                        help="Jugador arriba (Seat 1).")
    parser.add_argument("--model", type=str, default="latest",
                        help="Modelo NFSP: 'latest', 'best' o ruta a .pt.")
    parser.add_argument("--device", type=str, default="cpu",
                        help="Dispositivo de inferencia ('cpu' o 'cuda').")
    parser.add_argument("--delay", type=int, default=850,
                        help="Milisegundos entre jugadas de la IA (default: 850).")
    parser.add_argument("--hidden", action="store_true",
                        help="Ocultar cartas en modo IA vs IA hasta el Showdown.")
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    gui = PokerGUI(
        p0_kind=args.p0,
        p1_kind=args.p1,
        model_path=model_path,
        device=args.device,
        delay_ms=args.delay,
        reveal=not args.hidden,
    )
    gui.run()


if __name__ == "__main__":
    main()