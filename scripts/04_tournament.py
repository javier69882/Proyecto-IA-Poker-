"""Torneo de 4 agentes. --hands indica manos por duelo y semilla (50/50 por asiento).
Ejemplo: python -m scripts.04_tournament --hands 100 --simulations 100 --seeds 42
"""
import argparse
import csv
import hashlib
import itertools
import json
import math
import random
from pathlib import Path
from statistics import mean, stdev
from time import perf_counter

import numpy as np
import torch
from tqdm import tqdm
import config
from src.env_setup import make_env
from src.agents.monte_carlo import MonteCarloAgent
from src.agents.nfsp_agent import load_nfsp_agent
from src.agents.adaptive_nfsp import AdaptiveNFSPAgent

NAMES = {'mc_pure': 'MC puro', 'mc_bluff': 'MC faroles', 'nfsp': 'NFSP', 'adaptive': 'NFSP adaptativo'}
ACTIONS = ('Fold', 'Check/Call', 'Medio pozo', 'Pozo', 'All-in')
T95 = (12.706,4.303,3.182,2.776,2.571,2.447,2.365,2.306,2.262,2.228,2.201,2.179,2.160,2.145,2.131,2.120,2.110,2.101,2.093,2.086,2.080,2.074,2.069,2.064,2.060,2.056,2.052,2.048,2.045,2.042)

class MeasuredAgent:
    use_raw = False
    def __init__(self, agent, name):
        self.agent, self.name = agent, name
        self.actions = [0]*5
        self.seconds = 0.0
        self.weak_raises = 0

    def eval_step(self, state):
        start = perf_counter()
        with torch.no_grad():
            action, info = self.agent.eval_step(state)
        self.seconds += perf_counter()-start
        if action not in state['legal_actions'] or not 0 <= int(action) < 5:
            raise RuntimeError(f'{self.name}: acción ilegal {action}')
        action = int(action)
        if self.name.startswith('mc_'):
            win = float(info['win_probability'])
            if self.name == 'mc_pure':
                raw = state['raw_obs']
                to_call = max(0, max(raw['all_chips'])-raw['my_chips'])
                invests = action >= 2 or (action == 1 and to_call > 0)
                if invests and (win <= self.agent.win_threshold or info['ev'][action] <= 0):
                    raise RuntimeError('MC puro incumplió su restricción de inversión.')
            if action >= 2 and win <= .5:
                self.weak_raises += 1
        self.actions[action] += 1
        return action, info

    def step(self, state):
        return self.eval_step(state)[0]


def make_agent(name, args, seed, env, model):
    if name.startswith('mc_'):
        return MonteCarloAgent(num_actions=env.num_actions, simulations=args.simulations,
            seed=seed, allow_bluff=name=='mc_bluff', win_threshold=args.win_threshold,
            fold_equity=args.fold_equity)
    base = load_nfsp_agent(str(model), device=args.device)
    if not hasattr(base,'agent'):
        raise RuntimeError('Se requiere un checkpoint rich_v1 del proyecto.')
    base.agent.evaluate_with = 'average_policy'
    if hasattr(base.agent,'policy_network'):
        base.agent.policy_network.eval()
    if name == 'adaptive':
        return AdaptiveNFSPAgent(base,window=args.window,exploit_strength=args.strength)
    return base


def run_match(a,b,seed,args,model):
    rows, seats = [], []
    for seat in (0,1):
        half_seed = 2*seed+seat
        env = make_env(seed=half_seed)
        if env.num_players != 2 or env.num_actions != 5:
            raise RuntimeError('Se requiere No-Limit Hold’em heads-up.')
        env.game.dealer_id = 0
        bb = float(env.game.big_blind)
        if not math.isfinite(bb) or bb<=0:
            raise RuntimeError('Ciega grande inválida.')
        x = MeasuredAgent(make_agent(a,args,half_seed,env,model),a)
        y = MeasuredAgent(make_agent(b,args,(half_seed+1)%2**32,env,model),b)
        # Agentes nuevos por mitad: memoria adaptativa limpia, pesos sin entrenamiento.
        random.seed(half_seed); np.random.seed(half_seed); torch.manual_seed(half_seed)
        env.set_agents([x,y] if seat==0 else [y,x])
        for hand in tqdm(range(1,args.hands//2+1),desc=f'{NAMES[a]} vs {NAMES[b]} | seed {seed} | asiento A={seat}',unit='mano'):
            _, payoffs=env.run(is_training=False)
            if len(payoffs)!=2:
                raise RuntimeError(f'Payoffs inválidos: {payoffs}')
            pa,pb=float(payoffs[seat]),float(payoffs[1-seat])
            if not (math.isfinite(pa) and math.isfinite(pb) and math.isclose(pa+pb,0,abs_tol=1e-8)):
                raise RuntimeError(f'Payoffs inválidos: {payoffs}')
            rows.append(dict(agent_a=a,agent_b=b,seed=seed,half_seed=half_seed,seat_a=seat,hand=hand,
                big_blind=bb,payoff_a_chips=pa,payoff_b_chips=pb,payoff_a_bb=pa/bb,payoff_b_bb=pb/bb))
        for agent,s in ((x,seat),(y,1-seat)):
            profile=agent.agent.get_opponent_profile() if agent.name=='adaptive' else None
            seats.append(dict(agent_a=a,agent_b=b,seed=seed,seat_a=seat,agent=agent.name,seat=s,
                decisions=sum(agent.actions),decision_seconds=agent.seconds,
                weak_raises=agent.weak_raises if agent.name.startswith('mc_') else None,
                profile=json.dumps(profile,ensure_ascii=False) if profile is not None else '',
                **{f'action_{i}':v for i,v in enumerate(agent.actions)}))
    return rows,seats


def summary(rows,seats,a,b,agent):
    side='a' if agent==a else 'b'
    values=[r[f'payoff_{side}_bb'] for r in rows]
    seed_groups={}
    for r,v in zip(rows,values):
        seed_groups.setdefault(r['seed'],[]).append(v)
    rates=[100*mean(v) for v in seed_groups.values()]
    k=len(rates); bb100=100*mean(values)
    # IC t sobre medias por semilla: no supone independencia mano a mano.
    margin=T95[min(k-1,30)-1]*stdev(rates)/math.sqrt(k) if k>=2 else None
    own=[s for s in seats if s['agent']==agent]
    actions=[sum(s[f'action_{i}'] for s in own) for i in range(5)]
    n=len(values); wins=sum(v>0 for v in values); losses=sum(v<0 for v in values); d=sum(actions)
    return dict(agent=agent,opponent=b if agent==a else a,seeds=k,hands=n,wins=wins,losses=losses,ties=n-wins-losses,
        win_rate_pct=100*wins/n,total_chips=sum(r[f'payoff_{side}_chips'] for r in rows),total_bb=sum(values),bb100=bb100,
        ci95_seed_low=bb100-margin if margin is not None else None,ci95_seed_high=bb100+margin if margin is not None else None,
        decisions=d,mean_decision_ms=1000*sum(s['decision_seconds'] for s in own)/d if d else None,
        weak_raises=sum(s['weak_raises'] for s in own) if agent.startswith('mc_') else None,
        **{f'action_{i}':v for i,v in enumerate(actions)})


def save_csv(path,rows):
    tmp=path.with_suffix('.csv.tmp')
    with tmp.open('w',encoding='utf-8-sig',newline='') as f:
        writer=csv.DictWriter(f,fieldnames=list(rows[0])); writer.writeheader(); writer.writerows(rows)
    tmp.replace(path)


def aggregate(rows,seats):
    groups={}; sg={}; matches={}; by_seed=[]; matchup=[]
    for r in rows:
        groups.setdefault((r['agent_a'],r['agent_b'],r['seed']),[]).append(r)
    for r in seats:
        sg.setdefault((r['agent_a'],r['agent_b'],r['seed']),[]).append(r)
    for (a,b,seed),rr in groups.items():
        ss=sg[a,b,seed]
        by_seed.extend(dict(seed=seed,**summary(rr,ss,a,b,p)) for p in (a,b))
        pair=matches.setdefault((a,b),([],[])); pair[0].extend(rr); pair[1].extend(ss)
    for (a,b),(rr,ss) in matches.items():
        matchup.extend(summary(rr,ss,a,b,p) for p in (a,b))
    ranking=[]
    for a in NAMES:
        own=[s for s in matchup if s['agent']==a]
        if own:
            n=sum(s['hands'] for s in own); total=sum(s['total_bb'] for s in own)
            ranking.append(dict(agent=a,opponents=len(own),hands=n,total_bb=total,bb100=100*total/n,
                                win_rate_pct=100*sum(s['wins'] for s in own)/n))
    ranking.sort(key=lambda r:r['bb100'],reverse=True)
    return matchup,by_seed,ranking


def save_plots(prefix,summaries,ranking,rows):
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    names=[a for a in NAMES if any(r['agent']==a for r in ranking)]
    lookup={(s['agent'],s['opponent']):s['bb100'] for s in summaries}
    matrix=np.array([[lookup.get((a,b),np.nan) for b in names] for a in names])
    vmax=max(1.0,float(np.nanmax(np.abs(matrix))))
    fig,ax=plt.subplots(figsize=(8,6)); im=ax.imshow(matrix,cmap='RdBu',vmin=-vmax,vmax=vmax)
    ax.set_xticks(range(len(names)),[NAMES[a] for a in names],rotation=20,ha='right')
    ax.set_yticks(range(len(names)),[NAMES[a] for a in names])
    ax.set(xlabel='Rival',ylabel='Agente',title='Rentabilidad por enfrentamiento (BB/100)')
    for i,j in itertools.product(range(len(names)),repeat=2):
        v=matrix[i,j]
        ax.text(j,i,'—' if np.isnan(v) else f'{v:+.1f}',ha='center',va='center',color='white' if np.isfinite(v) and abs(v)>vmax*.6 else 'black')
    fig.colorbar(im,ax=ax,label='BB/100'); fig.tight_layout(); fig.savefig(str(prefix)+'_matrix.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(8,4.5)); ax.bar([NAMES[r['agent']] for r in ranking],[r['bb100'] for r in ranking])
    ax.axhline(0,color='gray',lw=1); ax.set(ylabel='BB/100',title='Rentabilidad global del torneo'); ax.tick_params(axis='x',labelrotation=15)
    fig.tight_layout(); fig.savefig(str(prefix)+'_ranking.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5))
    for a in names:
        counts=np.array([sum(s[f'action_{i}'] for s in summaries if s['agent']==a) for i in range(5)])
        ax.plot(ACTIONS,100*counts/max(1,counts.sum()),marker='o',label=NAMES[a])
    ax.set(ylabel='Porcentaje de decisiones',title='Distribución de acciones'); ax.legend(); fig.tight_layout()
    fig.savefig(str(prefix)+'_actions.png',dpi=150); plt.close(fig)
    fig,ax=plt.subplots(figsize=(10,5)); pairs={}
    for r in rows:
        pairs.setdefault((r['agent_a'],r['agent_b']),[]).append(r)
    for (a,b),group in pairs.items():
        # Intercalar asientos para visualizar el rendimiento balanceado.
        group.sort(key=lambda r:(r['seed'],r['hand'],r['seat_a']))
        vals=np.array([r['payoff_a_bb'] for r in group]); n=np.arange(1,len(vals)+1)
        ax.plot(n,100*np.cumsum(vals)/n,label=f'{NAMES[a]} vs {NAMES[b]}')
    ax.axhline(0,color='gray',lw=1); ax.set(xlabel='Manos (asientos intercalados)',ylabel='BB/100 del primer agente',title='Rentabilidad acumulada por duelo')
    ax.legend(fontsize=8); fig.tight_layout(); fig.savefig(str(prefix)+'_curves.png',dpi=150); plt.close(fig)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('--hands',type=int,default=10000,help='Manos por duelo y semilla (par).')
    p.add_argument('--simulations',type=int,default=1000)
    p.add_argument('--seeds',type=int,nargs='+',default=[42,123,2026])
    p.add_argument('--seed',type=int,help='Atajo para una sola semilla.')
    p.add_argument('--model',default='latest',help='latest, best o ruta local .pt')
    p.add_argument('--device',default='cpu',help='cpu o cuda')
    p.add_argument('--win-threshold',type=float,default=.5)
    p.add_argument('--fold-equity',type=float,default=.10)
    p.add_argument('--window',type=int,default=100)
    p.add_argument('--strength',type=float,default=.35)
    p.add_argument('--agents',nargs='+',choices=list(NAMES),default=list(NAMES),help='Subconjunto de agentes (mínimo dos).')
    p.add_argument('--no-plot',action='store_true')
    args=p.parse_args()
    if args.seed is not None:
        args.seeds=[args.seed]
    if args.hands<4 or args.hands%2 or args.simulations<1:
        p.error('hands debe ser par >=4 y simulations >=1.')
    if len(set(args.seeds))!=len(args.seeds) or any(not 0<=s<2**31 for s in args.seeds):
        p.error('Semillas únicas en [0, 2**31).')
    if len(args.agents)<2 or len(set(args.agents))!=len(args.agents):
        p.error('Selecciona al menos dos agentes distintos.')
    if not .5<=args.win_threshold<1 or not 0<=args.fold_equity<=.5 or args.window<1 or not 0<=args.strength<=1:
        p.error('Parámetros de estrategia inválidos.')
    args.agents=[a for a in NAMES if a in args.agents]
    model=Path(config.MODELS_DIR)/f'nfsp_{args.model}_deploy.pt' if args.model in ('latest','best') else Path(args.model).expanduser().resolve()
    uses_nfsp=any(a in ('nfsp','adaptive') for a in args.agents)
    if uses_nfsp and not model.is_file():
        p.error(f'No existe el modelo: {model}')
    if uses_nfsp and args.device.startswith('cuda') and not torch.cuda.is_available():
        p.error('CUDA no disponible; usa --device cpu.')
    pairs=list(itertools.combinations(args.agents,2)); total=len(pairs)*len(args.seeds)*args.hands
    metadata=vars(args).copy(); metadata['model_path']=str(model) if uses_nfsp else None
    metadata['model_sha256']=hashlib.sha256(model.read_bytes()).hexdigest() if uses_nfsp else None
    tag=hashlib.sha256(json.dumps(metadata,sort_keys=True).encode()).hexdigest()[:10]
    prefix=f'tournament_h{args.hands}_s{args.simulations}_{tag}'
    logs=Path(config.LOGS_DIR); plots=Path(config.PLOTS_DIR)
    logs.mkdir(parents=True,exist_ok=True); plots.mkdir(parents=True,exist_ok=True)
    print(f'\n{len(pairs)} duelos x {len(args.seeds)} semillas x {args.hands} manos = {total:,} manos')
    print(f'Modelo: {metadata["model_path"]} | Resultados: {prefix}\n')
    rows=[]; seats=[]; metadata['complete']=False; meta_path=logs/f'{prefix}_config.json'
    meta_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8'); start=perf_counter()
    for a,b in pairs:
        for seed in args.seeds:
            r,s=run_match(a,b,seed,args,model); rows.extend(r); seats.extend(s)
            stats=summary(r,s,a,b,a)
            print(f'{NAMES[a]} vs {NAMES[b]} | seed {seed} | {stats["bb100"]:+.2f} BB/100 para A')
            # Guarda cada réplica terminada; no reanuda automáticamente.
            matchup,by_seed,ranking=aggregate(rows,seats)
            for suffix,data in [('hands',rows),('seats',seats),('by_seed',by_seed),('matchups',matchup),('ranking',ranking)]:
                save_csv(logs/f'{prefix}_{suffix}.csv',data)
    metadata['complete']=True; metadata['elapsed_seconds']=perf_counter()-start
    meta_path.write_text(json.dumps(metadata,indent=2,ensure_ascii=False),encoding='utf-8')
    print('\n--- Ranking global (descriptivo) ---')
    for r in ranking:
        print(f'{NAMES[r["agent"]]:20s} {r["bb100"]:+9.2f} BB/100 | {r["hands"]:,} manos')
    print('\n--- Duelos (perspectiva del primer agente) ---')
    for a,b in pairs:
        s=next(r for r in matchup if r['agent']==a and r['opponent']==b)
        ci=(f' | IC95% entre semillas [{s["ci95_seed_low"]:+.2f}, {s["ci95_seed_high"]:+.2f}]' if s['ci95_seed_low'] is not None else ' | IC no disponible con una semilla')
        print(f'{NAMES[a]} vs {NAMES[b]}: {s["bb100"]:+.2f} BB/100{ci}')
    if not args.no_plot:
        save_plots(plots/prefix,matchup,ranking,rows)
    print(f'\nCSV y configuración: {logs}\nGráficos: {plots if not args.no_plot else "desactivados"}')
    print('Los IC entre semillas son aproximados; tres réplicas no garantizan conclusiones robustas.')

if __name__=='__main__':
    main()
