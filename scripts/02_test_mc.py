"""Evaluación reproducible de Monte Carlo puro y con faroles contra Random.

Desde la raíz: python -m scripts.02_test_mc --hands 1000 --simulations 500
--hands indica el total POR modo, repartido por igual entre los dos asientos.
"""
import argparse
import csv
import math
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import config
from rlcard.agents import RandomAgent
from src.agents.monte_carlo import MonteCarloAgent
from src.env_setup import make_env
from tqdm import tqdm

ACTION_NAMES = ('Fold', 'Check/Call', 'Medio pozo', 'Pozo', 'All-in')
MODE_NAMES = {'pure': 'MC puro', 'bluff': 'MC con faroles'}


class CheckedAgent:
    """Instrumenta decisiones sin modificar la política del agente."""
    use_raw = False

    def __init__(self, agent, pure=False):
        self.agent = agent
        self.pure = pure
        self.actions = [0] * len(ACTION_NAMES)
        self.elapsed = 0.0
        self.weak_raises = 0

    def eval_step(self, state):
        start = perf_counter()
        action, info = self.agent.eval_step(state)
        self.elapsed += perf_counter() - start
        if action not in state['legal_actions']:
            raise RuntimeError(f'Acción ilegal: {action}')
        action = int(action)
        if isinstance(self.agent, MonteCarloAgent):
            win = info['win_probability']
            if self.pure:
                chips = state['raw_obs']['all_chips']
                my_chips = state['raw_obs']['my_chips']
                to_call = max(0, max(chips) - my_chips)
                invests = action >= 2 or (action == 1 and to_call > 0)
                if invests and (win <= self.agent.win_threshold or info['ev'][action] <= 0):
                    raise RuntimeError('El modo puro incumplió su política de inversión.')
            if action >= 2 and win <= 0.5:
                self.weak_raises += 1
        self.actions[action] += 1
        return action, info

    def step(self, state):
        return self.eval_step(state)[0]


def summarize(rows, mc_actions, random_actions, elapsed, weak_raises):
    """Payoff normalizado a BB por mano antes de calcular BB/100."""
    values = [row['payoff_bb'] for row in rows]
    n = len(values)
    avg = mean(values)
    se = stdev(values) / math.sqrt(n) if n > 1 else 0.0
    wins = sum(v > 0 for v in values)
    losses = sum(v < 0 for v in values)
    decisions = sum(mc_actions)
    return {
        'hands': n,
        'wins': wins,
        'losses': losses,
        'ties': n - wins - losses,
        'win_rate_pct': 100 * wins / n,
        'total_chips': sum(row['payoff_chips'] for row in rows),
        'total_bb': sum(values),
        'bb100': 100 * avg,
        'ci95_low': 100 * (avg - 1.96 * se),
        'ci95_high': 100 * (avg + 1.96 * se),
        'p_vs_zero': math.erfc(abs(avg / se) / math.sqrt(2)) if se > 0 else None,
        'mc_decisions': decisions,
        'mean_decision_ms': 1000 * elapsed / decisions if decisions else 0.0,
        'raises_win_prob_le_50': weak_raises,
        **{f'mc_action_{i}': count for i, count in enumerate(mc_actions)},
        **{f'random_action_{i}': count for i, count in enumerate(random_actions)},
    }


def run_match(mode, args):
    rows = []
    mc_counts = [0] * 5
    random_counts = [0] * 5
    elapsed = 0.0
    weak_raises = 0
    for seat in (0, 1):
        # Las mismas semillas y asientos en ambos modos. Un entorno nuevo
        # evita que la ejecución anterior afecte las secuencias aleatorias.
        seed = args.seed + seat
        env = make_env(seed=seed)
        if env.num_players != 2 or env.num_actions != 5:
            raise RuntimeError('Se requiere No-Limit Hold’em heads-up con 5 acciones.')
        # RLCard conserva el dealer elegido al inicializar el juego.
        # Fijarlo y cambiar de asiento asegura igual cantidad de SB y BB.
        env.game.dealer_id = 0
        big_blind = float(env.game.big_blind)
        if big_blind <= 0:
            raise RuntimeError('La ciega grande debe ser positiva.')
        mc = CheckedAgent(MonteCarloAgent(
            num_actions=env.num_actions, simulations=args.simulations,
            seed=seed, allow_bluff=(mode == 'bluff'),
            win_threshold=args.win_threshold, fold_equity=args.fold_equity,
        ), pure=(mode == 'pure'))
        opponent = CheckedAgent(RandomAgent(num_actions=env.num_actions))
        env.set_agents([mc, opponent] if seat == 0 else [opponent, mc])
        for hand in tqdm(range(1, args.hands // 2 + 1),
                         desc=f'{MODE_NAMES[mode]} | asiento {seat}', unit='mano'):
            _, payoffs = env.run(is_training=False)
            if len(payoffs) != 2 or not math.isclose(float(sum(payoffs)), 0.0, abs_tol=1e-8):
                raise RuntimeError(f'Payoffs inválidos: {payoffs}')
            payoff = float(payoffs[seat])
            if not math.isfinite(payoff):
                raise RuntimeError('Payoff no finito.')
            rows.append({'mode': mode, 'seat': seat, 'hand': hand,
                         'seed': seed, 'simulations': args.simulations,
                         'big_blind': big_blind, 'payoff_chips': payoff,
                         'payoff_bb': payoff / big_blind})
        mc_counts = [a + b for a, b in zip(mc_counts, mc.actions)]
        random_counts = [a + b for a, b in zip(random_counts, opponent.actions)]
        elapsed += mc.elapsed
        weak_raises += mc.weak_raises
    stats = summarize(rows, mc_counts, random_counts, elapsed, weak_raises)
    return rows, {'mode': mode, 'seed': args.seed, 'simulations': args.simulations,
                  'win_threshold': args.win_threshold, 'fold_equity': args.fold_equity if mode == 'bluff' else 0.0,
                  **stats}


def print_summary(stats):
    print(f"\n--- {MODE_NAMES[stats['mode']]} vs Random ---")
    print(f"Manos: {stats['hands']} | Ganadas: {stats['wins']} | "
          f"Perdidas: {stats['losses']} | Empatadas: {stats['ties']}")
    print(f"Win rate: {stats['win_rate_pct']:.2f}%")
    print(f"Balance: {stats['total_chips']:+.2f} fichas / {stats['total_bb']:+.2f} BB")
    print(f"BB/100: {stats['bb100']:+.2f} | IC95% aprox.: "
          f"[{stats['ci95_low']:+.2f}, {stats['ci95_high']:+.2f}]")
    if stats['p_vs_zero'] is not None:
        print(f"p (rendimiento frente a cero, aprox.): {stats['p_vs_zero']:.4g}")
    print(f"Tiempo promedio por decisión MC: {stats['mean_decision_ms']:.2f} ms")
    print(f"Subidas con P(victoria) <= 50%: {stats['raises_win_prob_le_50']}")
    for i, name in enumerate(ACTION_NAMES):
        mc_n = stats[f'mc_action_{i}']
        rnd_n = stats[f'random_action_{i}']
        mc_total = stats['mc_decisions']
        rnd_total = sum(stats[f'random_action_{j}'] for j in range(5))
        print(f'  {name:12s}: MC {mc_n:6d} ({100 * mc_n / max(1, mc_total):5.1f}%) | '
              f'Random {rnd_n:6d} ({100 * rnd_n / max(1, rnd_total):5.1f}%)')


def save_csv(path, rows):
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open('w', encoding='utf-8', newline='') as file:
        writer = csv.DictWriter(file, fieldnames=list(rows[0]))
        writer.writeheader()
        writer.writerows(rows)


def save_plot(path, rows, summaries):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    path.parent.mkdir(parents=True, exist_ok=True)
    fig, axes = plt.subplots(1, 2, figsize=(12, 5))
    for stats in summaries:
        mode = stats['mode']
        halves = [[r['payoff_bb'] for r in rows if r['mode'] == mode and r['seat'] == s]
                  for s in (0, 1)]
        # Intercalar asientos para mostrar una curva balanceada.
        values = [value for pair in zip(*halves) for value in pair]
        total = 0.0
        balance = []
        for i, value in enumerate(values, 1):
            total += value
            balance.append(100 * total / i)
        axes[0].plot(range(1, len(balance) + 1), balance, label=MODE_NAMES[mode])
    names = [MODE_NAMES[s['mode']] for s in summaries]
    axes[1].bar(names, [s['bb100'] for s in summaries],
                yerr=[s['ci95_high'] - s['bb100'] for s in summaries], capsize=5)
    axes[0].set(xlabel='Manos (asientos intercalados)', ylabel='BB/100', title='Rendimiento acumulado')
    axes[0].legend()
    axes[1].set(ylabel='BB/100', title='Rendimiento final e IC95% aproximado')
    for ax in axes:
        ax.axhline(0, linestyle='--', color='gray', linewidth=1)
        ax.grid(axis='y', alpha=0.2)
    fig.suptitle('Monte Carlo vs RandomAgent')
    fig.tight_layout()
    fig.savefig(path, dpi=150)
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--hands', type=int, default=1000, help='Manos por modo (par, mínimo 4).')
    parser.add_argument('--simulations', type=int, default=500, help='Simulaciones por decisión.')
    parser.add_argument('--mode', choices=('pure', 'bluff', 'both'), default='both')
    parser.add_argument('--seed', type=int, default=config.SEED)
    parser.add_argument('--win-threshold', type=float, default=0.5)
    parser.add_argument('--fold-equity', type=float, default=0.10)
    parser.add_argument('--no-plot', action='store_true')
    args = parser.parse_args()
    if args.hands < 4 or args.hands % 2:
        parser.error('--hands debe ser par y mayor o igual a 4.')
    if args.simulations < 1:
        parser.error('--simulations debe ser positivo.')
    if not 0 <= args.seed <= 2**32 - 2:
        parser.error('--seed debe estar entre 0 y 2**32 - 2.')
    if not 0.5 <= args.win_threshold < 1:
        parser.error('--win-threshold debe estar en [0.5, 1).')
    if not 0 <= args.fold_equity <= 0.5:
        parser.error('--fold-equity debe estar en [0, 0.5].')
    modes = ('pure', 'bluff') if args.mode == 'both' else (args.mode,)
    rows, summaries = [], []
    for mode in modes:
        match_rows, stats = run_match(mode, args)
        rows.extend(match_rows)
        summaries.append(stats)
        print_summary(stats)
    # Nombres reproducibles y separados por configuración experimental.
    prefix = (f'mc_vs_random_{args.mode}_h{args.hands}_s{args.simulations}'
              f'_seed{args.seed}_w{args.win_threshold:g}_f{args.fold_equity:g}')
    hands_path = Path(config.LOGS_DIR) / f'{prefix}_hands.csv'
    summary_path = Path(config.LOGS_DIR) / f'{prefix}_summary.csv'
    save_csv(hands_path, rows)
    save_csv(summary_path, summaries)
    print(f'\nResultados: {hands_path}\nResumen: {summary_path}')
    if not args.no_plot:
        plot_path = Path(config.PLOTS_DIR) / f'{prefix}.png'
        save_plot(plot_path, rows, summaries)
        print(f'Gráfico: {plot_path}')
    print('Nota: los IC y valores p usan una aproximación normal por mano; '
          'no constituyen una prueba de diferencia directa entre modos.')


if __name__ == '__main__':
    main()
