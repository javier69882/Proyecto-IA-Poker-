import rlcard
from rlcard.utils import set_seed
import config


def make_env(seed: int = config.SEED):
    """Crea y devuelve un entorno de Texas Hold'em configurado en RLCard."""
    set_seed(seed)
    env = rlcard.make(
        config.ENV_NAME,
        config={
            "seed": seed,
            "game_num_players": config.NUM_PLAYERS,
        },
    )
    return env