import wandb

import wandb

from lru_comparison.experiments.exp2_noise_free_and_noisy_sequences.exp2_experiment import (
    NoiseFreeNoisySeqExp,
)
from lru_comparison.utils import set_seed

SEED = 42

hidden_size = 64
emb_dim = 16
batch_size = 32
lr = 1e-3
n_epochs = 600


def run_experiment(task_type):
    wandb_cfg_base = {
        "task": f"2{task_type}",
        "epochs": n_epochs,
        "hidden_size": hidden_size,
        "emb_dim": emb_dim,
        "batch_size": batch_size,
        "lr": lr,
    }
    lags = [5, 10, 20, 30, 50, 100, 150]
    n_distractors = [2, 10, 20]
    for lag in lags:
        for n_distr in n_distractors:
            set_seed(SEED)
            print(f"{lag=}, {n_distr=}")
            wandb_config = {**wandb_cfg_base, "lag": lag, "n_distractors": n_distr}
            wandb.init(
                project="LSTM_LRU_EXPERIMENT_2",
                name=f"task_{task_type}_lag_{lag}_n_distractors_{n_distr}",
                config=wandb_config,
                reinit=True,
                tags=[f"task_{task_type}", f"lag_{lag}", f"n_distractors_{n_distr}"],
            )

            experiment = NoiseFreeNoisySeqExp(
                task_type, lr, batch_size, emb_dim, hidden_size, lag, n_distr, seed=SEED
            )
            experiment.run_experiment()

            wandb.finish()


if __name__ == "__main__":
    types = ["a", "b", "c"]
    for t_type in types:
        run_experiment(t_type)
