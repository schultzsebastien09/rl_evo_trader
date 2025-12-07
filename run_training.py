import yaml
from src.evolution import EvolutionManager
from src.utils import load_config

def main():
    cfg = load_config()

    evo = EvolutionManager(cfg)
    evo.run_training_loop()

if __name__ == "__main__":
    main()
