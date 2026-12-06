import argparse
import contextlib
import io
import math
import os
import time
import warnings

warnings.filterwarnings("ignore", message="Unable to import Axes3D")

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
from tqdm import tqdm

import config
from src.env_setup import make_env
from src.agents.nfsp_agent import load_nfsp_agent
from src.agents.adaptive_nfsp import AdaptiveNFSPAgent

ACTION_NAMES = ["Fold", "Check/Call", "½ Pozo", "Pozo", "All-in"]


class C:
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"


def resolve_model_path(model_arg: str) -> str:
    if model_arg == "latest":
        return os.path.join(config.MODELS_DIR, "nfsp_latest_deploy.pt")
    if model_arg == "best":
        return os.path.join(config.MODELS_DIR, "nfsp_best_deploy.pt")
    return model_arg


def run_half_match(env, adaptive_agent, pure_agent, adaptive_seat: int, num_hands: int, desc: str):
    """Ejecuta una mitad del duelo en un asiento fijo y registra payoffs y acciones."""
    adaptive_agent.reset_memory()
    if adaptive_seat == 0:
        env.set_agents([adaptive_agent, pure_agent])
        pure_seat = 1
    else:
        env.set_agents([pure_agent, adaptive_agent])
        pure_seat = 0

    adaptive_payoffs = np.empty(num_hands, dtype=np.float64)
    adaptive_actions = np.zeros(5, dtype=np.int64)
    pure_actions = np.zeros(5, dtype=np.int64)

    for i in tqdm(range(num_hands), desc=desc, unit=" manos", dynamic_ncols=True):
        trajectories, payoffs = env.run(is_training=False)
        adaptive_payoffs[i] = float(payoffs[adaptive_seat])

        for act in trajectories[adaptive_seat][1::2]:
            idx = int(act)
            if 0 <= idx < 5:
                adaptive_actions[idx] += 1

        for act in trajectories[pure_seat][1::2]:
            idx = int(act)
            if 0 <= idx < 5:
                pure_actions[idx] += 1

    profile = adaptive_agent.get_opponent_profile()
    return adaptive_payoffs, adaptive_actions, pure_actions, profile


def summarize_stats(payoffs: np.ndarray):
    n = len(payoffs)
    mean_bb = float(np.mean(payoffs))
    std_bb = float(np.std(payoffs, ddof=1)) if n > 1 else 0.0
    se_bb = std_bb / math.sqrt(n) if n > 0 else 0.0

    bb100 = mean_bb * 100.0
    ci95 = 1.96 * se_bb * 100.0
    z_score = (mean_bb / se_bb) if se_bb > 0 else 0.0
    p_value = math.erfc(abs(z_score) / math.sqrt(2.0)) if se_bb > 0 else 1.0

    wins = int(np.sum(payoffs > 0))
    ties = int(np.sum(payoffs == 0))
    losses = int(np.sum(payoffs < 0))
    return {
        "n": n,
        "bb100": bb100,
        "ci95": ci95,
        "z": z_score,
        "p": p_value,
        "wins": wins,
        "ties": ties,
        "losses": losses,
    }


def save_comparison_plot(payoffs_s0: np.ndarray, payoffs_s1: np.ndarray, plot_path: str, model_label: str):
    os.makedirs(os.path.dirname(plot_path), exist_ok=True)
    # Intercalamos las dos mitades para ver la evolución balanceada sin sesgo de asiento
    interleaved = np.empty(len(payoffs_s0) + len(payoffs_s1), dtype=np.float64)
    interleaved[0::2] = payoffs_s0
    interleaved[1::2] = payoffs_s1

    n = len(interleaved)
    step = max(1, n // 400)
    idx = np.arange(step, n + 1, step)

    cumsum = np.cumsum(interleaved)
    cum_bb100 = (cumsum[idx - 1] / idx) * 100.0

    # Banda de IC 95% acumulada
    cum_sq = np.cumsum(interleaved ** 2)
    means = cumsum[idx - 1] / idx
    variances = np.maximum(0.0, (cum_sq[idx - 1] / idx) - (means ** 2))
    ci95 = 1.96 * np.sqrt(variances / idx) * 100.0

    plt.figure(figsize=(10, 5), dpi=150)
    plt.axhline(0.0, color="#666666", linestyle="--", linewidth=1.0, label="Empate (0 BB/100)")
    plt.fill_between(idx, cum_bb100 - ci95, cum_bb100 + ci95, color="#1f77b4", alpha=0.18, label="IC 95%")
    plt.plot(idx, cum_bb100, color="#1f77b4", linewidth=2.0, label="NFSP Adaptativo vs NFSP Puro")

    plt.title(f"Torneo H2H: NFSP Adaptativo vs NFSP Puro ({model_label})")
    plt.xlabel("Manos jugadas (asientos balanceados)")
    plt.ylabel("Rendimiento acumulado (BB / 100 manos)")
    plt.grid(True, alpha=0.25)
    plt.legend(loc="best")
    plt.tight_layout()
    plt.savefig(plot_path)
    plt.close()


def main():
    parser = argparse.ArgumentParser(description="Torneo H2H: NFSP Puro vs NFSP Adaptativo")
    parser.add_argument(
        "--model", type=str, default="latest",
        help="Modelo base: 'latest', 'best', o ruta a un .pt (default: latest).",
    )
    parser.add_argument(
        "--hands", type=int, default=20000,
        help="Total de manos del torneo (se divide 50/50 por asiento, default: 20000).",
    )
    parser.add_argument(
        "--strength", type=float, default=0.35,
        help="Fuerza de explotación del adaptativo (default: 0.35).",
    )
    parser.add_argument(
        "--window", type=int, default=100,
        help="Ventana móvil de memoria en manos (default: 100).",
    )
    parser.add_argument(
        "--device", type=str, default="cpu",
        help="Dispositivo de inferencia: 'cpu' o 'cuda' (default: cpu para no interferir con entrenamiento).",
    )
    parser.add_argument(
        "--seed", type=int, default=config.SEED + 500,
        help="Semilla base del torneo.",
    )
    args = parser.parse_args()

    model_path = resolve_model_path(args.model)
    if not os.path.exists(model_path):
        raise FileNotFoundError(f"No se encontró el modelo en: {model_path}")

    half_hands = max(100, args.hands // 2)
    total_hands = half_hands * 2
    model_label = os.path.basename(model_path)

    print(f"\n{C.CYAN}{C.BOLD}=== Torneo H2H: NFSP Adaptativo vs NFSP Puro ==={C.RESET}")
    print(f"Modelo base:  {C.BOLD}{model_label}{C.RESET} | Dispositivo: {C.GREEN}{args.device}{C.RESET}")
    print(f"Manos:        {C.BOLD}{total_hands:,}{C.RESET} ({half_hands:,} por asiento)")
    print(f"Adaptativo:   window={args.window} | exploit_strength={args.strength}\n")

    with contextlib.redirect_stdout(io.StringIO()):
        pure_agent = load_nfsp_agent(model_path, device=args.device)
        base_for_adaptive = load_nfsp_agent(model_path, device=args.device)

    adaptive_agent = AdaptiveNFSPAgent(
        base_for_adaptive,
        window=args.window,
        exploit_strength=args.strength,
    )

    t0 = time.time()
    env_r1 = make_env(seed=args.seed)
    p_s0, act_ad_0, act_pu_0, prof_0 = run_half_match(
        env_r1, adaptive_agent, pure_agent, adaptive_seat=0,
        num_hands=half_hands, desc=f"{C.CYAN}Ronda 1 (Adaptativo=Seat 0){C.RESET}",
    )

    env_r2 = make_env(seed=args.seed + 1)
    p_s1, act_ad_1, act_pu_1, prof_1 = run_half_match(
        env_r2, adaptive_agent, pure_agent, adaptive_seat=1,
        num_hands=half_hands, desc=f"{C.CYAN}Ronda 2 (Adaptativo=Seat 1){C.RESET}",
    )
    elapsed = time.time() - t0

    all_payoffs = np.concatenate([p_s0, p_s1])
    st_s0 = summarize_stats(p_s0)
    st_s1 = summarize_stats(p_s1)
    st_all = summarize_stats(all_payoffs)

    ad_actions = act_ad_0 + act_ad_1
    pu_actions = act_pu_0 + act_pu_1
    ad_pct = 100.0 * ad_actions / max(1, ad_actions.sum())
    pu_pct = 100.0 * pu_actions / max(1, pu_actions.sum())

    # Veredicto estadístico
    if st_all["p"] < 0.05:
        if st_all["bb100"] > 0:
            verdict = f"{C.GREEN}{C.BOLD}GANA NFSP ADAPTATIVO (estadísticamente significativo, p={st_all['p']:.4f}){C.RESET}"
        else:
            verdict = f"{C.YELLOW}{C.BOLD}GANA NFSP PURO (estadísticamente significativo, p={st_all['p']:.4f}){C.RESET}"
    else:
        verdict = f"{C.CYAN}{C.BOLD}EMPATE TÉCNICO (diferencia dentro del margen de azar, p={st_all['p']:.4f}){C.RESET}"

    score_color = C.GREEN if st_all["bb100"] >= 0 else C.RED
    print(f"\n{C.BOLD}--- Resultados (desde perspectiva de NFSP Adaptativo) ---{C.RESET}")
    print(f"Ronda 1 (Seat 0):  {st_s0['bb100']:+7.2f} ± {st_s0['ci95']:5.2f} BB/100")
    print(f"Ronda 2 (Seat 1):  {st_s1['bb100']:+7.2f} ± {st_s1['ci95']:5.2f} BB/100")
    print(f"GLOBAL ({total_hands:,}):  {score_color}{C.BOLD}{st_all['bb100']:+7.2f} ± {st_all['ci95']:5.2f} BB/100{C.RESET}")
    print(f"Manos G / E / P:   {st_all['wins']:,} / {st_all['ties']:,} / {st_all['losses']:,}")
    print(f"Veredicto:         {verdict}")
    print(f"Tiempo total:      {elapsed:.1f}s ({total_hands / max(elapsed, 1e-6):.0f} manos/s)")

    print(f"\n{C.BOLD}--- Distribución de acciones ---{C.RESET}")
    print(f"{'Acción':<14} {'NFSP Puro':>12} {'Adaptativo':>12} {'Delta':>10}")
    for i, name in enumerate(ACTION_NAMES):
        delta = ad_pct[i] - pu_pct[i]
        print(f"{name:<14} {pu_pct[i]:11.2f}% {ad_pct[i]:11.2f}% {delta:+9.2f}%")

    print(f"\n{C.BOLD}--- Perfil detectado sobre NFSP Puro (última ventana) ---{C.RESET}")
    print(f"Ronda 1: {prof_0}")
    print(f"Ronda 2: {prof_1}")

    plot_path = os.path.join(config.PLOTS_DIR, "puro_vs_adaptativo.png")
    save_comparison_plot(p_s0, p_s1, plot_path, model_label)
    print(f"\nGráfico guardado en: {C.BLUE}{plot_path}{C.RESET}\n")


if __name__ == "__main__":
    main()