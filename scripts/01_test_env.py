from rlcard.agents import RandomAgent
import config
from src.env_setup import make_env


def main():
    print(f"Entorno: {config.ENV_NAME} | Jugadores: {config.NUM_PLAYERS}")
    print(f"Dispositivo detectado: {config.DEVICE}")

    env = make_env()

    # Creamos dos agentes aleatorios solo para verificar el simulador
    agents = [RandomAgent(num_actions=env.num_actions) for _ in range(env.num_players)]
    env.set_agents(agents)

    print(f"Dimensión del estado (obs): {env.state_shape[0]}")
    print(f"Número de acciones posibles: {env.num_actions}\n")

    # Simular 5 manos de prueba
    total_payoffs = [0.0, 0.0]
    for mano in range(1, 6):
        trajectories, payoffs = env.run(is_training=False)
        total_payoffs[0] += payoffs[0]
        total_payoffs[1] += payoffs[1]
        print(f"Mano {mano} -> Payoffs (P0, P1): [{payoffs[0]:+.2f}, {payoffs[1]:+.2f}]")

    print(f"\nSimulador funcionando correctamente. Balance 5 manos: {total_payoffs}")


if __name__ == "__main__":
    main()