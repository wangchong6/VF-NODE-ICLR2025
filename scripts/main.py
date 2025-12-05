import os
import sys
import hydra
from omegaconf import DictConfig, OmegaConf

SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))
sys.path.append(os.path.dirname(SCRIPT_DIR))

from engine import Trainer


@hydra.main(config_path="../confs", config_name="default", version_base="1.3")
def main(cfg: DictConfig):
    print(OmegaConf.to_yaml(cfg))
    output_dir = hydra.core.hydra_config.HydraConfig.get().runtime.output_dir
    trainer = Trainer(cfg, output_dir)
    trainer.fit()
    trainer.evaluate()


if __name__ == "__main__":
    main()
