import argparse
import contextlib
import io
import itertools
import os
import re
import signal
import time
import warnings

warnings.filterwarnings("ignore", message="Unable to import Axes3D")

import torch
from tqdm import tqdm
from rlcard.agents import RandomAgent
from rlcard.utils import reorganize, tournament

import config
from src.env_setup import make_env
from src.agents.nfsp_agent import (
    create_nfsp_agent,
    save_nfsp_checkpoint,
    save_nfsp_deploy,
    load_nfsp_agent,
)
from src.utils.metrics import TrainingLogger

torch.set_float32_matmul_precision("high")
torch.set_num_threads(1)

RE_RL_LOSS = re.compile(r"rl-loss:\s*([0-9.eE+-]+)")
RE_SL_LOSS = re.compile(r"sl-loss:\s*([0-9.eE+-]+)")


class C:
    """Colores ANSI para la terminal."""
    RESET   = "\033[0m"
    BOLD    = "\033[1m"
    DIM     = "\033[2m"
    RED     = "\033[91m"
    GREEN   = "\033[92m"
    YELLOW  = "\033[93m"
    BLUE    = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN    = "\033[96m"


def main():
    parser = argparse.ArgumentParser(description="Entrenamiento Self-Play de NFSP")
    parser.add_argument(
        "--resume", action="store_true",
        help="Reanudar entrenamiento desde el último checkpoint completo guardado.",
    )
    parser.add_argument(
        "--episodes", type=int, default=None,
        help="Límite opcional de episodios (si no se indica, usa config.py; None = infinito).",
    )
    args = parser.parse_args()

    cfg = config.NFSP_CONFIG
    num_episodes = args.episodes if args.episodes is not None else cfg["num_episodes"]
    evaluate_every = cfg["evaluate_every"]
    evaluate_num = cfg["evaluate_num"]

    env = make_env(seed=config.SEED)
    eval_env = make_env(seed=config.SEED + 100)

    ckpt0_path = os.path.join(config.MODELS_DIR, "nfsp_agent0_ckpt.pt")
    ckpt1_path = os.path.join(config.MODELS_DIR, "nfsp_agent1_ckpt.pt")
    csv_path = os.path.join(config.LOGS_DIR, f"nfsp_{config.ENV_NAME}.csv")
    plot_path = os.path.join(config.PLOTS_DIR, f"nfsp_{config.ENV_NAME}.png")

    can_resume = args.resume and os.path.exists(ckpt0_path) and os.path.exists(ckpt1_path)
    logger = TrainingLogger(csv_path=csv_path, plot_path=plot_path, resume=can_resume)

    if can_resume:
        print(f"{C.CYAN}Reanudando entrenamiento desde el último checkpoint completo...{C.RESET}")
        with contextlib.redirect_stdout(io.StringIO()):
            agent_0 = load_nfsp_agent(ckpt0_path, device=config.DEVICE, apply_config=True)
            agent_1 = load_nfsp_agent(ckpt1_path, device=config.DEVICE, apply_config=True)
        start_ep = logger.last_episode + 1
        best_payoff = logger.best_reward
    else:
        if args.resume:
            print(f"{C.YELLOW}No se encontraron checkpoints previos. Iniciando desde cero...{C.RESET}")
        agent_0 = create_nfsp_agent(env, device=config.DEVICE)
        agent_1 = create_nfsp_agent(env, device=config.DEVICE)
        start_ep = 1
        best_payoff = float("-inf")

    env.set_agents([agent_0, agent_1])
    random_agent = RandomAgent(num_actions=eval_env.num_actions)
    eval_env.set_agents([agent_0, random_agent])

    # Configurar iterador infinito o con tope
    is_infinite = (num_episodes is None) or (num_episodes <= 0)
    if is_infinite:
        ep_iter = itertools.count(start_ep)
        pbar_total = None
        target_label = f"{C.MAGENTA}INFINITO (sin límite){C.RESET}"
    else:
        ep_iter = range(start_ep, num_episodes + 1)
        pbar_total = num_episodes
        target_label = f"{C.CYAN}{num_episodes:,}{C.RESET}"

    # Pausa segura: primer Ctrl+C pausa en el próximo checkpoint; segundo fuerza salida
    pause_requested = False
    pause_notified = False
    def handle_sigint(signum, frame):
        nonlocal pause_requested
        if not pause_requested:
            pause_requested = True
        else:
            raise KeyboardInterrupt

    signal.signal(signal.SIGINT, handle_sigint)

    print(f"\n{C.CYAN}{C.BOLD}=== Entrenamiento NFSP (Self-Play) ==={C.RESET}")
    print(f"Entorno:     {C.BOLD}{config.ENV_NAME}{C.RESET} | Dispositivo: {C.GREEN}{config.DEVICE}{C.RESET}")
    print(f"Episodios:   {C.BOLD}{start_ep:,}{C.RESET} -> {target_label} | Checkpoint cada: {C.BOLD}{evaluate_every:,}{C.RESET} manos")
    print(f"Batch/Freq:  batch={cfg['batch_size']} | train_every={cfg['train_every']} | red={cfg['hidden_layers_sizes']}")
    print(f"{C.DIM}Tip: Presiona Ctrl+C una vez para pausar limpiamente en el próximo checkpoint.{C.RESET}\n")

    start_time = time.time()
    last_rl_loss = None
    last_sl_loss = None

    pbar = tqdm(
        ep_iter,
        initial=start_ep - 1,
        total=pbar_total,
        desc=f"{C.CYAN}NFSP{C.RESET}",
        unit=" manos",
        dynamic_ncols=True,
    )

    try:
        for episode in pbar:
            if pause_requested and not pause_notified:
                pause_notified = True
                tqdm.write(
                    f"\n{C.YELLOW}{C.BOLD}[PAUSA PROGRAMADA]{C.RESET} "
                    f"{C.YELLOW}Se detendrá limpiamente al completar el próximo checkpoint. "
                    f"(Presiona Ctrl+C otra vez solo para forzar salida inmediata).{C.RESET}"
                )
            agent_0.sample_episode_policy()
            agent_1.sample_episode_policy()

            trajectories, payoffs = env.run(is_training=True)
            trajectories = reorganize(trajectories, payoffs)

            # Capturamos los logs internos de RLCard para mantener la consola limpia
            buf = io.StringIO()
            with contextlib.redirect_stdout(buf):
                for ts in trajectories[0]:
                    agent_0.feed(ts)
                for ts in trajectories[1]:
                    agent_1.feed(ts)

            if buf.tell() > 0:
                out = buf.getvalue()
                m_rl = RE_RL_LOSS.findall(out)
                if m_rl:
                    last_rl_loss = float(m_rl[-1])
                m_sl = RE_SL_LOSS.findall(out)
                if m_sl:
                    last_sl_loss = float(m_sl[-1])

            if episode % evaluate_every == 0:
                avg_payoff = tournament(eval_env, evaluate_num)[0]
                bb100 = avg_payoff * 100.0
                logger.log(episode, avg_payoff)
                logger.plot(title=f"NFSP ({config.ENV_NAME}) vs Random")

                save_nfsp_deploy(agent_0, config.MODELS_DIR, "nfsp_latest_deploy.pt")

                is_new_best = avg_payoff > best_payoff
                if is_new_best:
                    best_payoff = avg_payoff
                    save_nfsp_deploy(agent_0, config.MODELS_DIR, "nfsp_best_deploy.pt")

                save_nfsp_checkpoint(agent_0, config.MODELS_DIR, "nfsp_agent0_ckpt.pt")
                save_nfsp_checkpoint(agent_1, config.MODELS_DIR, "nfsp_agent1_ckpt.pt")

                score_color = C.GREEN if bb100 >= 0 else C.RED
                best_badge = f" {C.GREEN}{C.BOLD}★ NUEVO RÉCORD{C.RESET}" if is_new_best else ""
                rl_str = f"{last_rl_loss:.1f}" if last_rl_loss is not None else "--"
                sl_str = f"{last_sl_loss:.3f}" if last_sl_loss is not None else "--"
                elapsed_min = (time.time() - start_time) / 60.0

                tqdm.write(
                    f"{C.CYAN}{C.BOLD}[Ep {episode:>9,}]{C.RESET} "
                    f"vs Random: {score_color}{C.BOLD}{bb100:+7.1f} BB/100{C.RESET} "
                    f"{C.DIM}(Mejor: {best_payoff * 100:+.1f}){C.RESET} | "
                    f"{C.MAGENTA}rl:{rl_str} sl:{sl_str}{C.RESET} | "
                    f"{C.DIM}{elapsed_min:.1f}m{C.RESET}{best_badge}"
                )

                if pause_requested:
                    tqdm.write(
                        f"\n{C.GREEN}{C.BOLD}✔ Checkpoint del episodio {episode:,} guardado. "
                        f"Pausa completada.{C.RESET}"
                    )
                    break

    except KeyboardInterrupt:
        print(f"\n{C.RED}Sesión interrumpida antes del checkpoint. El último checkpoint válido sigue intacto.{C.RESET}")

    finally:
        pbar.close()
        elapsed = (time.time() - start_time) / 60.0
        print(f"\n{C.CYAN}{C.BOLD}Sesión finalizada en {elapsed:.1f} min.{C.RESET}")
        print(f"Modelo liviano (equipo): {C.GREEN}{os.path.join(config.MODELS_DIR, 'nfsp_best_deploy.pt')}{C.RESET}")
        print(f"Gráfico actualizado:     {C.BLUE}{plot_path}{C.RESET}")
        print(f"Para continuar luego:    {C.YELLOW}python3 -m scripts.03_train_nfsp --resume{C.RESET}\n")


if __name__ == "__main__":
    main()