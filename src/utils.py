import random, yaml, torch, numpy as np

def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)

def load_config(path):
    with open(path) as f:
        return yaml.safe_load(f)
